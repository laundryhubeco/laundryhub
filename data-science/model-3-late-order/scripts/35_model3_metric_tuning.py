from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
)

# ------------------------------------------------------------------
# KONFIGURASI
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"
OUT_DIR = ROOT / "experiments" / "model3_metric_tuning"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
THRESHOLD = 0.50
VALIDATION_MONTHS = [
    "2026-03", "2026-04", "2026-05",
    "2026-06", "2026-07", "2026-08",
]
C_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
CLASS_WEIGHTS = ["balanced", None]
BAYESIAN_ALPHA = 5.0

print("=" * 70)
print("MODEL 3 - EXPERIMENT A+B: FEATURE SET & LOGISTIC REGRESSION TUNING")
print("=" * 70)

# ------------------------------------------------------------------
# 1. LOAD & FILTER DATA (IDENTIK DENGAN SCRIPT 34)
# ------------------------------------------------------------------
orders = pd.read_csv(DATA_DIR / "orders_supabase.csv")
items = pd.read_csv(DATA_DIR / "order_items_supabase.csv")

for col in ["received_at", "estimated_completed_at", "completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col], format="mixed", errors="coerce", utc=True
    )

data = orders[
    (orders["data_source"] == "historical")
    & orders["received_at"].notna()
    & orders["estimated_completed_at"].notna()
    & orders["completed_at"].notna()
    & orders["customer_id"].notna()
].copy()

data["late"] = (
    data["completed_at"] > data["estimated_completed_at"]
).astype(int)
data["actual_completion_hours"] = (
    data["completed_at"] - data["received_at"]
).dt.total_seconds() / 3600
data["estimated_duration_hours"] = (
    data["estimated_completed_at"] - data["received_at"]
).dt.total_seconds() / 3600

# ------------------------------------------------------------------
# 2. ITEM FEATURES (TERSEDIA SAAT ORDER DITERIMA)
# ------------------------------------------------------------------
item_features = (
    items.groupby("order_id")
    .agg(
        quantity=("quantity", "sum"),
        unit_price=("unit_price", "mean"),
        service_name=("service_name_snapshot", "first"),
    )
    .reset_index()
)

data = data.merge(
    item_features,
    left_on="id",
    right_on="order_id",
    how="left",
    validate="one_to_one",
)

if data["service_name"].isna().any():
    raise ValueError("Ada service_name yang kosong.")

# ------------------------------------------------------------------
# 3. TIME & ETA FEATURES (WIB / ASIA/JAKARTA)
# ------------------------------------------------------------------
received_wib = data["received_at"].dt.tz_convert("Asia/Jakarta")
eta_wib = data["estimated_completed_at"].dt.tz_convert("Asia/Jakarta")

data["received_hour"] = received_wib.dt.hour
data["received_dayofweek"] = received_wib.dt.day_of_week
data["day_of_week"] = received_wib.dt.day_of_week
data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
data["received_hour_wib"] = received_wib.dt.hour
data["is_late_afternoon"] = (data["received_hour"] >= 17).astype(int)
data["eta_dayofweek"] = eta_wib.dt.day_of_week
data["month"] = received_wib.dt.strftime("%Y-%m")
data["rec_date"] = received_wib.dt.date

data = data.sort_values("received_at").reset_index(drop=True)

# Konversi waktu ke nanodetik konsisten (aman untuk pandas 2.x dan 3.x)
def to_epoch_ns(series: pd.Series) -> np.ndarray:
    dtype_str = str(series.dtype)
    values = series.astype("int64").to_numpy()
    if "datetime64[us" in dtype_str:
        return values * np.int64(1_000)
    if "datetime64[ms" in dtype_str:
        return values * np.int64(1_000_000)
    if "datetime64[s" in dtype_str:
        return values * np.int64(1_000_000_000)
    return values

rec_ns = to_epoch_ns(data["received_at"])
comp_ns = to_epoch_ns(data["completed_at"])

# ------------------------------------------------------------------
# 4. CUSTOMER HISTORY (STRICTLY CAUSAL: completed_at < received_at)
# ------------------------------------------------------------------
data["customer_previous_orders"] = 0
data["customer_previous_late_count"] = 0
data["customer_previous_late_rate"] = 0.0

for _, group in data.groupby("customer_id"):
    idx = group.index.to_numpy()
    g_comp = comp_ns[idx]
    g_rec = rec_ns[idx]
    g_late = group["late"].to_numpy()

    sort_idx = np.argsort(g_comp)
    g_comp_sorted = g_comp[sort_idx]
    g_late_sorted = g_late[sort_idx]

    cum_late = np.concatenate([[0], np.cumsum(g_late_sorted)])
    prev_count = np.searchsorted(g_comp_sorted, g_rec, side="left")
    prev_late = cum_late[prev_count]
    prev_rate = np.divide(
        prev_late,
        prev_count,
        out=np.zeros(len(group), dtype=float),
        where=prev_count > 0,
    )

    data.loc[group.index, "customer_previous_orders"] = prev_count
    data.loc[group.index, "customer_previous_late_count"] = prev_late
    data.loc[group.index, "customer_previous_late_rate"] = prev_rate

# ------------------------------------------------------------------
# 5. SHORT-WINDOW QUEUE / LOAD FEATURES (STRICTLY CAUSAL)
# ------------------------------------------------------------------
qty = data["quantity"].to_numpy(dtype=float)
comp_order = np.argsort(comp_ns)
comp_sorted = comp_ns[comp_order]
cum_qty_comp = np.concatenate([[0.0], np.cumsum(qty[comp_order])])
cum_qty_rec = np.concatenate([[0.0], np.cumsum(qty)])

n_rec_before = np.arange(len(data))
n_comp_before = np.searchsorted(comp_sorted, rec_ns, side="left")

data["active_orders"] = n_rec_before - n_comp_before
data["active_qty"] = cum_qty_rec[n_rec_before] - cum_qty_comp[n_comp_before]
data["day_order_seq"] = data.groupby("rec_date").cumcount()

for hours in [3, 6, 12]:
    window_ns = np.int64(hours * 3600) * np.int64(1_000_000_000)
    idx_lo = np.searchsorted(rec_ns, rec_ns - window_ns, side="left")
    data[f"rec_cnt_{hours}h"] = n_rec_before - idx_lo
    data[f"rec_qty_{hours}h"] = cum_qty_rec[n_rec_before] - cum_qty_rec[idx_lo]

# ------------------------------------------------------------------
# 6. MODEL 2 DURATION PREDICTIONS - EXPANDING MONTHLY (OOF)
# ------------------------------------------------------------------
DURATION_FEATURES = [
    "service_name",
    "day_of_week",
    "is_weekend",
    "received_hour_wib",
]

def build_duration_model() -> Pipeline:
    preprocessor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), ["service_name"]),
        ("numerical", "passthrough", ["day_of_week", "is_weekend", "received_hour_wib"]),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LinearRegression()),
    ])

data["predicted_completion_hours"] = np.nan

for month in sorted(data["month"].unique()):
    month_start = (
        pd.Period(month, freq="M")
        .start_time.tz_localize("Asia/Jakarta").tz_convert("UTC")
    )
    duration_train = data[
        (data["completed_at"] < month_start)
        & (data["received_at"] < month_start)
    ]
    duration_predict = data[data["month"] == month]

    if len(duration_train) < 30:
        continue

    duration_model = build_duration_model()
    duration_model.fit(
        duration_train[DURATION_FEATURES],
        duration_train["actual_completion_hours"],
    )
    data.loc[duration_predict.index, "predicted_completion_hours"] = (
        duration_model.predict(duration_predict[DURATION_FEATURES])
    )

data["predicted_duration_eta_gap"] = (
    data["predicted_completion_hours"] - data["estimated_duration_hours"]
)

# ------------------------------------------------------------------
# 7. HOLDOUT BOUNDARY (30% TERAKHIR TIDAK DISENTUH)
# ------------------------------------------------------------------
data = data.sort_values("received_at").reset_index(drop=True)
split_index = int(len(data) * 0.70)
holdout_start = data.iloc[split_index]["received_at"]

print("Total historical rows  :", len(data))
print("Development cutoff     :", holdout_start)
print("Development rows (70%) :", split_index)
print("Reserved test rows     :", len(data) - split_index, "(TIDAK DIEVALUASI)")

validation_months = []
for month in VALIDATION_MONTHS:
    month_end_exclusive = (
        (pd.Period(month, freq="M") + 1)
        .start_time.tz_localize("Asia/Jakarta").tz_convert("UTC")
    )
    if month_end_exclusive <= holdout_start:
        validation_months.append(month)

usable_data = data[data["predicted_completion_hours"].notna()].copy()
print("Usable rows (w/ Model2):", len(usable_data))
print("Dropped (no Model2 OOF):", len(data) - len(usable_data))
print("Validation months      :", validation_months)

# ------------------------------------------------------------------
# 8. DEFINISI FEATURE SET (ABLASI TERSTRUKTUR)
# ------------------------------------------------------------------
BASE_NUMERIC = [
    "received_hour",
    "received_dayofweek",
    "quantity",
    "unit_price",
    "total_amount",
]
HISTORY_NUMERIC = BASE_NUMERIC + [
    "customer_previous_orders",
    "customer_previous_late_rate",
]
SHORT_LOAD_NUMERIC = [
    "rec_cnt_3h",
    "rec_qty_3h",
    "rec_cnt_6h",
    "rec_qty_6h",
    "rec_qty_12h",
    "day_order_seq",
]
COMPACT_NO_HISTORY = [
    "received_hour",
    "received_dayofweek",
    "is_weekend",
    "is_late_afternoon",
    "eta_dayofweek",
    "quantity",
    "estimated_duration_hours",
    "predicted_completion_hours",
] + SHORT_LOAD_NUMERIC

FEATURE_SETS = {
    "baseline": BASE_NUMERIC,
    "customer_history": HISTORY_NUMERIC,
    "history_plus_duration": HISTORY_NUMERIC + ["predicted_completion_hours"],
    "history_plus_duration_gap": HISTORY_NUMERIC + [
        "predicted_completion_hours",
        "predicted_duration_eta_gap",
    ],
    "baseline_plus_eta_time": BASE_NUMERIC + [
        "is_weekend",
        "is_late_afternoon",
        "eta_dayofweek",
        "estimated_duration_hours",
    ],
    "baseline_plus_short_load": BASE_NUMERIC + SHORT_LOAD_NUMERIC + ["active_orders"],
    "compact_no_history": COMPACT_NO_HISTORY,
    "compact_with_history": COMPACT_NO_HISTORY + [
        "customer_previous_orders",
        "customer_previous_late_smoothed",
    ],
}

def build_classifier(numeric_features: list[str], c_value: float, class_weight):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, ["service_name"]),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=c_value,
            class_weight=class_weight,
            max_iter=3000,
            random_state=RANDOM_STATE,
        )),
    ])

# ------------------------------------------------------------------
# 9. MONTHLY WALK-FORWARD VALIDATION (SEMUA KONFIGURASI SAMA FOLD)
# ------------------------------------------------------------------
fold_results = []
temporal_audit = []
pred_store: dict[tuple[str, float, str], list[pd.DataFrame]] = {}

for month in validation_months:
    month_start = (
        pd.Period(month, freq="M")
        .start_time.tz_localize("Asia/Jakarta").tz_convert("UTC")
    )
    train_data = usable_data[
        (usable_data["received_at"] < month_start)
        & (usable_data["completed_at"] < month_start)
    ].copy()
    val_data = usable_data[usable_data["month"] == month].copy()

    # Bayesian smoothing dihitung HANYA dengan prior late rate dari train_data fold ini
    prior_late_rate = train_data["late"].mean()
    for part in (train_data, val_data):
        part["customer_previous_late_smoothed"] = (
            part["customer_previous_late_count"] + BAYESIAN_ALPHA * prior_late_rate
        ) / (part["customer_previous_orders"] + BAYESIAN_ALPHA)

    y_train = train_data["late"]
    y_val = val_data["late"]

    assert train_data["completed_at"].max() < month_start, "LEAKAGE: completed_at >= month_start!"
    assert train_data["received_at"].max() < month_start, "LEAKAGE: received_at >= month_start!"

    temporal_audit.append({
        "month": month,
        "month_start_utc": str(month_start),
        "n_train": len(train_data),
        "n_validation": len(val_data),
        "train_late_rate": float(y_train.mean()),
        "val_late_rate": float(y_val.mean()),
        "latest_train_completion_utc": str(train_data["completed_at"].max()),
        "leakage_check": "PASS",
    })

    for fs_name, num_cols in FEATURE_SETS.items():
        cols = num_cols + ["service_name"]
        for c_val in C_VALUES:
            for cw in CLASS_WEIGHTS:
                cw_label = "balanced" if cw == "balanced" else "none"
                model = build_classifier(num_cols, c_val, cw)
                model.fit(train_data[cols], y_train)

                probs = model.predict_proba(val_data[cols])[:, 1]
                preds = (probs >= THRESHOLD).astype(int)

                fold_results.append({
                    "month": month,
                    "feature_set": fs_name,
                    "C": c_val,
                    "class_weight": cw_label,
                    "n_train": len(train_data),
                    "n_validation": len(val_data),
                    "late_rate": y_val.mean(),
                    "pr_auc": average_precision_score(y_val, probs),
                    "roc_auc": roc_auc_score(y_val, probs),
                    "f1": f1_score(y_val, preds, zero_division=0),
                    "precision": precision_score(y_val, preds, zero_division=0),
                    "recall": recall_score(y_val, preds, zero_division=0),
                    "balanced_accuracy": balanced_accuracy_score(y_val, preds),
                })

                key = (fs_name, c_val, cw_label)
                pred_store.setdefault(key, []).append(pd.DataFrame({
                    "month": month,
                    "feature_set": fs_name,
                    "C": c_val,
                    "class_weight": cw_label,
                    "order_id": val_data["id"].values,
                    "actual_late": y_val.values,
                    "probability": probs,
                }))

# ------------------------------------------------------------------
# 10. SIMPAN & RINGKAS HASIL
# ------------------------------------------------------------------
fold_df = pd.DataFrame(fold_results)
fold_df.to_csv(OUT_DIR / "tuning_fold_metrics.csv", index=False)
pd.DataFrame(temporal_audit).to_csv(OUT_DIR / "temporal_audit.csv", index=False)

summary = (
    fold_df.groupby(["feature_set", "C", "class_weight"], as_index=False)
    .agg(
        mean_pr_auc=("pr_auc", "mean"),
        std_pr_auc=("pr_auc", "std"),
        mean_roc_auc=("roc_auc", "mean"),
        mean_f1=("f1", "mean"),
        mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean"),
        mean_balanced_accuracy=("balanced_accuracy", "mean"),
    )
    .sort_values("mean_pr_auc", ascending=False)
    .reset_index(drop=True)
)

ref_row = summary[
    (summary["feature_set"] == "history_plus_duration")
    & (summary["C"] == 100.0)
    & (summary["class_weight"] == "balanced")
]
ref_pr_auc = float(ref_row["mean_pr_auc"].iloc[0])
summary["delta_vs_script34"] = summary["mean_pr_auc"] - ref_pr_auc
summary.to_csv(OUT_DIR / "tuning_summary.csv", index=False)

best_per_fs = (
    summary.drop_duplicates("feature_set", keep="first")
    .sort_values("mean_pr_auc", ascending=False)
    .reset_index(drop=True)
)
best_per_fs.to_csv(OUT_DIR / "best_per_feature_set.csv", index=False)

# Simpan prediksi OOF untuk top 5 + referensi script 34
selected_keys = [
    (row["feature_set"], float(row["C"]), row["class_weight"])
    for _, row in summary.head(5).iterrows()
]
ref_key = ("history_plus_duration", 100.0, "balanced")
if ref_key not in selected_keys:
    selected_keys.append(ref_key)

top_preds = pd.concat(
    [df for key in selected_keys for df in pred_store[key]],
    ignore_index=True,
)
top_preds.to_csv(OUT_DIR / "top5_oof_predictions.csv", index=False)

# Pivot PR-AUC per bulan untuk top 5 + referensi script 34
fold_df["config"] = (
    fold_df["feature_set"]
    + "|C=" + fold_df["C"].astype(str)
    + "|" + fold_df["class_weight"]
)
selected_labels = [f"{fs}|C={c}|{cw}" for fs, c, cw in selected_keys]
monthly_pivot = (
    fold_df[fold_df["config"].isin(selected_labels)]
    .pivot(index="month", columns="config", values="pr_auc")
)
monthly_pivot.to_csv(OUT_DIR / "monthly_pr_auc_top5.csv")

print("\n" + "=" * 70)
print("TEMPORAL LEAKAGE AUDIT")
print("=" * 70)
print(pd.DataFrame(temporal_audit)[
    ["month", "n_train", "n_validation", "val_late_rate", "leakage_check"]
].to_string(index=False))

print("\n" + "=" * 70)
print(f"TOP 15 KONFIGURASI (Ref Script 34 PR-AUC = {ref_pr_auc:.4f})")
print("=" * 70)
print(summary.head(15).round(4).to_string(index=False))

print("\n" + "=" * 70)
print("TERBAIK PER FEATURE SET")
print("=" * 70)
print(best_per_fs.round(4).to_string(index=False))

print("\n" + "=" * 70)
print("PR-AUC PER BULAN (TOP 5 + REF SCRIPT 34)")
print("=" * 70)
print(monthly_pivot.round(4).to_string())

print("\nHasil disimpan ke:", OUT_DIR)
print("Folder monthly_duration_validation TIDAK diubah.")
print("Reserved final test TIDAK disentuh atau dievaluasi.")