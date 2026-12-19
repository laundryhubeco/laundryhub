from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    LinearRegression,
    HuberRegressor,
    LogisticRegression,
)
from sklearn.svm import SVC
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    GradientBoostingClassifier,
)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
)

# ------------------------------------------------------------------
# KONFIGURASI
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"
OUT_DIR = ROOT / "experiments" / "model3_algorithm_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
VALIDATION_MONTHS = [
    "2026-03", "2026-04", "2026-05",
    "2026-06", "2026-07", "2026-08",
]
BAYESIAN_ALPHA = 5.0

print("=" * 72)
print("MODEL 3 - EXPERIMENT C: NON-LINEAR ALGORITHMS & ROBUST MODEL 2 (HUBER)")
print("=" * 72)

# ------------------------------------------------------------------
# 1. LOAD & FILTER DATA (IDENTIK DENGAN SCRIPT 34 & 35)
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
# 2. ITEM FEATURES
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
    cum_late = np.concatenate([[0], np.cumsum(g_late[sort_idx])])
    prev_count = np.searchsorted(g_comp[sort_idx], g_rec, side="left")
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
# 5. SHORT-WINDOW LOAD FEATURES (UNTUK PERBANDINGAN compact_with_history)
# ------------------------------------------------------------------
qty = data["quantity"].to_numpy(dtype=float)
cum_qty_rec = np.concatenate([[0.0], np.cumsum(qty)])
n_rec_before = np.arange(len(data))
data["day_order_seq"] = data.groupby("rec_date").cumcount()

for hours in [3, 6, 12]:
    window_ns = np.int64(hours * 3600) * np.int64(1_000_000_000)
    idx_lo = np.searchsorted(rec_ns, rec_ns - window_ns, side="left")
    data[f"rec_cnt_{hours}h"] = n_rec_before - idx_lo
    data[f"rec_qty_{hours}h"] = cum_qty_rec[n_rec_before] - cum_qty_rec[idx_lo]

# ------------------------------------------------------------------
# 6. MODEL 2 OOF: OLS VS ROBUST HUBER REGRESSOR (EXPANDING MONTHLY)
# ------------------------------------------------------------------
DURATION_FEATURES = [
    "service_name",
    "day_of_week",
    "is_weekend",
    "received_hour_wib",
]

def build_duration_model(kind: str = "ols") -> Pipeline:
    num_step = StandardScaler() if kind == "huber" else "passthrough"
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["service_name"]),
        ("num", num_step, ["day_of_week", "is_weekend", "received_hour_wib"]),
    ])
    regressor = HuberRegressor(max_iter=500) if kind == "huber" else LinearRegression()
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", regressor),
    ])

data["pred_dur_ols"] = np.nan
data["pred_dur_huber"] = np.nan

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

    m_ols = build_duration_model("ols")
    m_ols.fit(
        duration_train[DURATION_FEATURES],
        duration_train["actual_completion_hours"],
    )
    data.loc[duration_predict.index, "pred_dur_ols"] = (
        m_ols.predict(duration_predict[DURATION_FEATURES])
    )

    m_huber = build_duration_model("huber")
    m_huber.fit(
        duration_train[DURATION_FEATURES],
        duration_train["actual_completion_hours"],
    )
    data.loc[duration_predict.index, "pred_dur_huber"] = (
        m_huber.predict(duration_predict[DURATION_FEATURES])
    )

# Evaluasi Model 2 OLS vs Huber khusus di 6 bulan validasi (development only)
m2_val = data[data["month"].isin(VALIDATION_MONTHS)].copy()
m2_rows = []
for label, col in [("OLS", "pred_dur_ols"), ("Huber", "pred_dur_huber")]:
    mae = mean_absolute_error(m2_val["actual_completion_hours"], m2_val[col])
    rmse = np.sqrt(mean_squared_error(m2_val["actual_completion_hours"], m2_val[col]))
    m2_rows.append({"model2_type": label, "mae_hours": mae, "rmse_hours": rmse})
m2_df = pd.DataFrame(m2_rows)
m2_df.to_csv(OUT_DIR / "model2_ols_vs_huber.csv", index=False)

print("\nPERBANDINGAN MODEL 2 (2026-03 s.d. 2026-08, DEVELOPMENT ONLY)")
print(m2_df.round(4).to_string(index=False))

# ------------------------------------------------------------------
# 7. HOLDOUT BOUNDARY (30% TERAKHIR TETAP STERIL)
# ------------------------------------------------------------------
data = data.sort_values("received_at").reset_index(drop=True)
split_index = int(len(data) * 0.70)
holdout_start = data.iloc[split_index]["received_at"]
usable_data = data[data["pred_dur_ols"].notna()].copy()

validation_months = []
for month in VALIDATION_MONTHS:
    month_end_exclusive = (
        (pd.Period(month, freq="M") + 1)
        .start_time.tz_localize("Asia/Jakarta").tz_convert("UTC")
    )
    if month_end_exclusive <= holdout_start:
        validation_months.append(month)

print("\nDevelopment cutoff :", holdout_start)
print("Reserved test rows :", len(data) - split_index, "(TIDAK DIEVALUASI)")
print("Validation months  :", validation_months)

# ------------------------------------------------------------------
# 8. FEATURE SETS TERPILIH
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
SHORT_LOAD = [
    "rec_cnt_3h",
    "rec_qty_3h",
    "rec_cnt_6h",
    "rec_qty_6h",
    "rec_qty_12h",
    "day_order_seq",
]
ETA_TIME_SMOOTH_CORE = [
    "received_hour",
    "received_dayofweek",
    "is_weekend",
    "is_late_afternoon",
    "eta_dayofweek",
    "quantity",
    "estimated_duration_hours",
    "customer_previous_orders",
    "customer_previous_late_smoothed",
]

FEATURE_SETS = {
    "history_plus_duration": HISTORY_NUMERIC + ["pred_dur_ols"],
    "baseline_plus_eta_time": BASE_NUMERIC + [
        "is_weekend",
        "is_late_afternoon",
        "eta_dayofweek",
        "estimated_duration_hours",
    ],
    "compact_with_history": [
        "received_hour",
        "received_dayofweek",
        "is_weekend",
        "is_late_afternoon",
        "eta_dayofweek",
        "quantity",
        "estimated_duration_hours",
        "pred_dur_ols",
        "customer_previous_orders",
        "customer_previous_late_smoothed",
    ] + SHORT_LOAD,
    "eta_smooth_ols": ETA_TIME_SMOOTH_CORE + ["pred_dur_ols"],
    "eta_smooth_huber": ETA_TIME_SMOOTH_CORE + ["pred_dur_huber"],
}

# ------------------------------------------------------------------
# 9. DAFTAR ALGORITMA (KOMPATIBEL REQUIREMENTS.TXT)
# ------------------------------------------------------------------
def make_model(model_name: str, numeric_features: list[str]):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer(
        [
            ("num", num_pipe, numeric_features),
            ("cat", cat_pipe, ["service_name"]),
        ],
        sparse_threshold=0,
    )

    use_sample_weight = False
    if model_name == "logreg_c100_none":
        clf = LogisticRegression(
            C=100.0, max_iter=3000, random_state=RANDOM_STATE
        )
    elif model_name == "logreg_c1_bal":
        clf = LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=3000,
            random_state=RANDOM_STATE,
        )
    elif model_name == "svm_rbf_c1_bal":
        clf = SVC(
            kernel="rbf", C=1.0, gamma="scale",
            class_weight="balanced", probability=True,
            random_state=RANDOM_STATE,
        )
    elif model_name == "svm_rbf_c03_none":
        clf = SVC(
            kernel="rbf", C=0.3, gamma="scale",
            probability=True, random_state=RANDOM_STATE,
        )
    elif model_name == "extra_trees_reg":
        clf = ExtraTreesClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=10,
            max_features="sqrt", class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=1,
        )
    elif model_name == "random_forest_reg":
        clf = RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=10,
            max_features="sqrt", class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=1,
        )
    elif model_name == "hist_gb_reg":
        clf = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.03, max_leaf_nodes=7,
            min_samples_leaf=25, l2_regularization=5.0,
            random_state=RANDOM_STATE,
        )
        use_sample_weight = True
    elif model_name == "grad_boost_reg":
        clf = GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.03, max_depth=2,
            min_samples_leaf=20, subsample=0.8,
            random_state=RANDOM_STATE,
        )
        use_sample_weight = True
    else:
        raise ValueError(f"Model tidak dikenal: {model_name}")

    return Pipeline([("prep", prep), ("clf", clf)]), use_sample_weight

MODEL_NAMES = [
    "logreg_c100_none",
    "logreg_c1_bal",
    "svm_rbf_c1_bal",
    "svm_rbf_c03_none",
    "extra_trees_reg",
    "random_forest_reg",
    "hist_gb_reg",
    "grad_boost_reg",
]

# ------------------------------------------------------------------
# 10. MONTHLY WALK-FORWARD VALIDATION
# ------------------------------------------------------------------
print("\nMenjalankan 5 feature set x 8 algoritma x 6 bulan (240 fits)...")
print("Mohon tunggu sekitar 1-2 menit...\n")

fold_results = []
pred_store: dict[tuple[str, str], list[pd.DataFrame]] = {}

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

    # Bayesian smoothing hanya memakai prior dari train_data fold ini
    prior_late = train_data["late"].mean()
    for part in (train_data, val_data):
        part["customer_previous_late_smoothed"] = (
            part["customer_previous_late_count"] + BAYESIAN_ALPHA * prior_late
        ) / (part["customer_previous_orders"] + BAYESIAN_ALPHA)

    assert train_data["completed_at"].max() < month_start, "LEAKAGE!"
    y_train = train_data["late"]
    y_val = val_data["late"]

    print(f"Month {month}: train={len(train_data)}, val={len(val_data)} [leakage=PASS]")

    for fs_name, num_cols in FEATURE_SETS.items():
        cols = num_cols + ["service_name"]
        for model_name in MODEL_NAMES:
            pipe, use_sw = make_model(model_name, num_cols)
            if use_sw:
                sw = compute_sample_weight("balanced", y_train)
                pipe.fit(train_data[cols], y_train, clf__sample_weight=sw)
            else:
                pipe.fit(train_data[cols], y_train)

            probs = pipe.predict_proba(val_data[cols])[:, 1]
            fold_results.append({
                "month": month,
                "feature_set": fs_name,
                "model": model_name,
                "n_train": len(train_data),
                "n_validation": len(val_data),
                "late_rate": y_val.mean(),
                "pr_auc": average_precision_score(y_val, probs),
                "roc_auc": roc_auc_score(y_val, probs),
            })

            key = (fs_name, model_name)
            pred_store.setdefault(key, []).append(pd.DataFrame({
                "month": month,
                "feature_set": fs_name,
                "model": model_name,
                "order_id": val_data["id"].values,
                "actual_late": y_val.values,
                "probability": probs,
            }))

# ------------------------------------------------------------------
# 11. SIMPAN & RINGKAS HASIL
# ------------------------------------------------------------------
fold_df = pd.DataFrame(fold_results)
fold_df.to_csv(OUT_DIR / "algo_fold_metrics.csv", index=False)

summary = (
    fold_df.groupby(["feature_set", "model"], as_index=False)
    .agg(
        mean_pr_auc=("pr_auc", "mean"),
        std_pr_auc=("pr_auc", "std"),
        mean_roc_auc=("roc_auc", "mean"),
    )
    .sort_values("mean_pr_auc", ascending=False)
    .reset_index(drop=True)
)
summary["delta_vs_script34"] = summary["mean_pr_auc"] - 0.3399
summary.to_csv(OUT_DIR / "algo_summary.csv", index=False)

best_per_model = (
    summary.drop_duplicates("model", keep="first")
    .sort_values("mean_pr_auc", ascending=False)
    .reset_index(drop=True)
)
best_per_model.to_csv(OUT_DIR / "best_per_model.csv", index=False)

# Simpan prediksi OOF untuk top 5 + anchor
selected_keys = [
    (row["feature_set"], row["model"])
    for _, row in summary.head(5).iterrows()
]
anchor_key = ("history_plus_duration", "logreg_c100_none")
if anchor_key not in selected_keys:
    selected_keys.append(anchor_key)

top_preds = pd.concat(
    [df for key in selected_keys for df in pred_store[key]],
    ignore_index=True,
)
top_preds.to_csv(OUT_DIR / "top5_algo_oof_predictions.csv", index=False)

fold_df["config"] = fold_df["feature_set"] + "|" + fold_df["model"]
selected_labels = [f"{fs}|{m}" for fs, m in selected_keys]
monthly_pivot = (
    fold_df[fold_df["config"].isin(selected_labels)]
    .pivot(index="month", columns="config", values="pr_auc")
)
monthly_pivot.to_csv(OUT_DIR / "monthly_pr_auc_top5.csv")

print("\n" + "=" * 72)
print("TOP 15 KOMBINASI (Ref Script 34 PR-AUC = 0.3399)")
print("=" * 72)
print(summary.head(15).round(4).to_string(index=False))

print("\n" + "=" * 72)
print("TERBAIK PER ALGORITMA")
print("=" * 72)
print(best_per_model.round(4).to_string(index=False))

print("\n" + "=" * 72)
print("PR-AUC PER BULAN (TOP 5)")
print("=" * 72)
print(monthly_pivot.round(4).to_string())

print("\nHasil disimpan ke:", OUT_DIR)
print("Reserved final test TIDAK disentuh atau dievaluasi.")