from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
)

# ------------------------------------------------------------------
# 1. KONFIGURASI FINAL (DIKUNCI DARI VALIDATION, TANPA TUNING ULANG)
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"

FINAL_DIR = ROOT / "experiments" / "model3_final_test"
MODEL_DIR = FINAL_DIR / "models"
METRIC_DIR = FINAL_DIR / "metrics"
REPORT_DIR = FINAL_DIR / "reports"

for folder in (MODEL_DIR, METRIC_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

MODEL2_PATH = MODEL_DIR / "model2_huber_duration.joblib"
MODEL3_PATH = MODEL_DIR / "model3_late_order_logreg.joblib"
CONFIG_PATH = MODEL_DIR / "final_model_config.json"
METRIC_PATH = METRIC_DIR / "final_test_metrics.csv"
MONTHLY_PATH = METRIC_DIR / "final_test_monthly_metrics.csv"
TIER_PATH = METRIC_DIR / "final_test_risk_tiers.csv"
PRED_PATH = REPORT_DIR / "final_test_predictions.csv"

# Pengaman evaluasi satu kali
protected_files = [
    MODEL2_PATH,
    MODEL3_PATH,
    CONFIG_PATH,
    METRIC_PATH,
    MONTHLY_PATH,
    TIER_PATH,
    PRED_PATH,
]
existing = [str(p) for p in protected_files if p.exists()]
if existing:
    raise FileExistsError(
        "Artefak final test sudah ada! Script dihentikan agar "
        "final test tidak dievaluasi ulang atau tertimpa:\n"
        + "\n".join(existing)
    )

RANDOM_STATE = 42
C_VALUE = 100.0
CLASS_WEIGHT = None
BAYESIAN_ALPHA = 5.0
THRESHOLD_HIGH = 0.38
THRESHOLD_MEDIUM = 0.32

DURATION_FEATURES = [
    "service_name",
    "day_of_week",
    "is_weekend",
    "received_hour_wib",
]

MODEL3_NUMERIC_FEATURES = [
    "received_hour",
    "received_dayofweek",
    "is_weekend",
    "is_late_afternoon",
    "eta_dayofweek",
    "quantity",
    "estimated_duration_hours",
    "customer_previous_orders",
    "customer_previous_late_smoothed",
    "pred_dur_huber",
]
MODEL3_CATEGORICAL_FEATURES = ["service_name"]
MODEL3_FEATURES = MODEL3_NUMERIC_FEATURES + MODEL3_CATEGORICAL_FEATURES

print("=" * 72)
print("MODEL 3 - FINALIZATION & ONE-TIME RESERVED FINAL TEST EVALUATION")
print("=" * 72)

# ------------------------------------------------------------------
# 2. LOAD & PREPARE DATA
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

item_features = (
    items.groupby("order_id")
    .agg(
        quantity=("quantity", "sum"),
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

# Customer history kausal (hanya pesanan yang selesai sebelum order diterima)
data["customer_previous_orders"] = 0
data["customer_previous_late_count"] = 0

for _, group in data.groupby("customer_id"):
    idx = group.index.to_numpy()
    g_comp = comp_ns[idx]
    g_rec = rec_ns[idx]
    g_late = group["late"].to_numpy()

    sort_idx = np.argsort(g_comp)
    cum_late = np.concatenate([[0], np.cumsum(g_late[sort_idx])])
    prev_count = np.searchsorted(g_comp[sort_idx], g_rec, side="left")
    prev_late = cum_late[prev_count]

    data.loc[group.index, "customer_previous_orders"] = prev_count
    data.loc[group.index, "customer_previous_late_count"] = prev_late

# ------------------------------------------------------------------
# 3. PEMISAHAN DEVELOPMENT (70%) VS RESERVED FINAL TEST (30%)
# ------------------------------------------------------------------
split_index = int(len(data) * 0.70)
holdout_start = data.iloc[split_index]["received_at"]

dev_all = data.iloc[:split_index].copy()
final_test = data.iloc[split_index:].copy()

# Hanya order development yang sudah selesai sebelum holdout_start yang boleh melatih
dev_completed = dev_all[dev_all["completed_at"] < holdout_start].copy()

assert dev_completed["received_at"].max() < holdout_start, "LEAKAGE received_at!"
assert dev_completed["completed_at"].max() < holdout_start, "LEAKAGE completed_at!"

print("Total historical rows      :", len(data))
print("Holdout start (UTC)        :", holdout_start)
print("Dev completed (Model2 fit) :", len(dev_completed))
print("Final test rows (30%)      :", len(final_test))

# ------------------------------------------------------------------
# 4. MODEL 2 HUBER: OOF UNTUK TRAINING MODEL 3, FULL DEV UNTUK TEST
# ------------------------------------------------------------------
def build_model2_huber() -> Pipeline:
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["service_name"]),
        ("num", StandardScaler(), ["day_of_week", "is_weekend", "received_hour_wib"]),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", HuberRegressor(max_iter=500)),
    ])

# OOF expanding monthly di dalam development set
dev_completed["pred_dur_huber"] = np.nan
for month in sorted(dev_completed["month"].unique()):
    month_start = (
        pd.Period(month, freq="M")
        .start_time.tz_localize("Asia/Jakarta").tz_convert("UTC")
    )
    m2_tr = dev_completed[
        (dev_completed["completed_at"] < month_start)
        & (dev_completed["received_at"] < month_start)
    ]
    m2_pr = dev_completed[dev_completed["month"] == month]
    if len(m2_tr) < 30:
        continue
    m2_tmp = build_model2_huber()
    m2_tmp.fit(m2_tr[DURATION_FEATURES], m2_tr["actual_completion_hours"])
    dev_completed.loc[m2_pr.index, "pred_dur_huber"] = m2_tmp.predict(
        m2_pr[DURATION_FEATURES]
    )

# Fit Model 2 Huber final pada seluruh dev_completed untuk inferensi test & produksi
model2_final = build_model2_huber()
model2_final.fit(
    dev_completed[DURATION_FEATURES],
    dev_completed["actual_completion_hours"],
)
final_test["pred_dur_huber"] = model2_final.predict(final_test[DURATION_FEATURES])

# Training rows Model 3 = dev_completed yang memiliki prediksi OOF Model 2
train_m3 = dev_completed[dev_completed["pred_dur_huber"].notna()].copy()
train_prior_late = float(train_m3["late"].mean())

for part in (train_m3, final_test):
    part["customer_previous_late_smoothed"] = (
        part["customer_previous_late_count"] + BAYESIAN_ALPHA * train_prior_late
    ) / (part["customer_previous_orders"] + BAYESIAN_ALPHA)

print("Model 3 training rows      :", len(train_m3))
print("Train prior late rate      :", round(train_prior_late, 4))
print("Temporal leakage check     : PASS")

# ------------------------------------------------------------------
# 5. FIT MODEL 3 FINAL & EVALUASI SATU KALI PADA RESERVED FINAL TEST
# ------------------------------------------------------------------
def build_model3_pipeline() -> Pipeline:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, MODEL3_NUMERIC_FEATURES),
        ("cat", cat_pipe, MODEL3_CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=C_VALUE,
            class_weight=CLASS_WEIGHT,
            max_iter=3000,
            random_state=RANDOM_STATE,
        )),
    ])

model3_final = build_model3_pipeline()
model3_final.fit(train_m3[MODEL3_FEATURES], train_m3["late"])

# Prediksi satu kali pada final test
y_test = final_test["late"].to_numpy()
probs = model3_final.predict_proba(final_test[MODEL3_FEATURES])[:, 1]
preds_high = (probs >= THRESHOLD_HIGH).astype(int)

def assign_risk_tier(p: float) -> str:
    if p >= THRESHOLD_HIGH:
        return "high"
    if p >= THRESHOLD_MEDIUM:
        return "medium"
    return "low"

risk_tiers = np.array([assign_risk_tier(p) for p in probs])

tn, fp, fn, tp = confusion_matrix(y_test, preds_high, labels=[0, 1]).ravel()
base_rate = float(y_test.mean())
prec = precision_score(y_test, preds_high, zero_division=0)
rec = recall_score(y_test, preds_high, zero_division=0)
f1 = f1_score(y_test, preds_high, zero_division=0)
bal_acc = balanced_accuracy_score(y_test, preds_high)
pr_auc = average_precision_score(y_test, probs)
roc_auc = roc_auc_score(y_test, probs)
brier = brier_score_loss(y_test, probs)
lift = prec / base_rate if base_rate > 0 else 0.0

m2_test_mae = mean_absolute_error(
    final_test["actual_completion_hours"], final_test["pred_dur_huber"]
)
m2_test_rmse = float(np.sqrt(mean_squared_error(
    final_test["actual_completion_hours"], final_test["pred_dur_huber"]
)))
eta_test_mae = mean_absolute_error(
    final_test["actual_completion_hours"], final_test["estimated_duration_hours"]
)

metrics_df = pd.DataFrame([{
    "n_train_model2": len(dev_completed),
    "n_train_model3": len(train_m3),
    "n_final_test": len(final_test),
    "actual_late_rate": base_rate,
    "mean_pred_prob": float(probs.mean()),
    "pr_auc": pr_auc,
    "roc_auc": roc_auc,
    "brier_score": brier,
    "threshold_high": THRESHOLD_HIGH,
    "alert_rate": float(preds_high.mean()),
    "precision": prec,
    "lift_vs_baseline": lift,
    "recall": rec,
    "f1": f1,
    "balanced_accuracy": bal_acc,
    "tp": int(tp),
    "fp": int(fp),
    "fn": int(fn),
    "tn": int(tn),
    "model2_huber_test_mae_hours": m2_test_mae,
    "model2_huber_test_rmse_hours": m2_test_rmse,
    "eta_baseline_test_mae_hours": eta_test_mae,
}])
metrics_df.to_csv(METRIC_PATH, index=False)

# Evaluasi per bulan pada final test
pred_df = pd.DataFrame({
    "order_id": final_test["id"].values,
    "order_code": final_test["order_code"].values,
    "received_at": final_test["received_at"].astype(str).values,
    "month": final_test["month"].values,
    "service_name": final_test["service_name"].values,
    "actual_late": y_test,
    "pred_dur_huber_hours": final_test["pred_dur_huber"].values,
    "probability": probs,
    "predicted_late_high": preds_high,
    "risk_tier": risk_tiers,
})
pred_df.to_csv(PRED_PATH, index=False)

monthly_rows = []
for m, g in pred_df.groupby("month", sort=True):
    yt = g["actual_late"].to_numpy()
    pr = g["probability"].to_numpy()
    ph = g["predicted_late_high"].to_numpy()
    if len(np.unique(yt)) < 2:
        continue
    monthly_rows.append({
        "month": m,
        "n": len(g),
        "actual_late_rate": yt.mean(),
        "mean_pred_prob": pr.mean(),
        "pr_auc": average_precision_score(yt, pr),
        "roc_auc": roc_auc_score(yt, pr),
        "alert_rate": ph.mean(),
        "precision": precision_score(yt, ph, zero_division=0),
        "recall": recall_score(yt, ph, zero_division=0),
        "f1": f1_score(yt, ph, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(yt, ph),
    })
monthly_df = pd.DataFrame(monthly_rows)
monthly_df.to_csv(MONTHLY_PATH, index=False)

# Distribusi tier risiko pada final test
tier_rows = []
for tier in ["low", "medium", "high"]:
    g = pred_df[pred_df["risk_tier"] == tier]
    tier_rows.append({
        "risk_tier": tier,
        "count": len(g),
        "share_pct": len(g) / len(pred_df) * 100 if len(pred_df) else 0.0,
        "actual_late_rate": g["actual_late"].mean() if len(g) else np.nan,
        "mean_pred_prob": g["probability"].mean() if len(g) else np.nan,
    })
tier_df = pd.DataFrame(tier_rows)
tier_df.to_csv(TIER_PATH, index=False)

# ------------------------------------------------------------------
# 6. SIMPAN ARTEFAK MODEL & CONFIG UNTUK INTEGRASI FASTAPI
# ------------------------------------------------------------------
joblib.dump(model2_final, MODEL2_PATH)
joblib.dump(model3_final, MODEL3_PATH)

config = {
    "model_name": "model3_late_order_eta_smooth_huber_logreg",
    "model2_duration_algorithm": "HuberRegressor(max_iter=500)",
    "model3_classifier_algorithm": "LogisticRegression(C=100.0, class_weight=None, max_iter=3000)",
    "random_state": RANDOM_STATE,
    "holdout_start_utc": str(holdout_start),
    "n_train_model2": int(len(dev_completed)),
    "n_train_model3": int(len(train_m3)),
    "n_final_test": int(len(final_test)),
    "bayesian_alpha": BAYESIAN_ALPHA,
    "train_prior_late_rate": train_prior_late,
    "threshold_high": THRESHOLD_HIGH,
    "threshold_medium": THRESHOLD_MEDIUM,
    "risk_tier_rules": {
        "high": f"probability >= {THRESHOLD_HIGH}",
        "medium": f"{THRESHOLD_MEDIUM} <= probability < {THRESHOLD_HIGH}",
        "low": f"probability < {THRESHOLD_MEDIUM}",
    },
    "model2_features": DURATION_FEATURES,
    "model3_numeric_features": MODEL3_NUMERIC_FEATURES,
    "model3_categorical_features": MODEL3_CATEGORICAL_FEATURES,
    "validation_reference": {
        "validation_months": ["2026-03", "2026-04", "2026-05", "2026-06", "2026-07", "2026-08"],
        "mean_pr_auc": 0.3510,
        "std_pr_auc": 0.0235,
        "mean_roc_auc": 0.5108,
        "script34_baseline_pr_auc": 0.3399,
    },
    "final_test_metrics": {
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "brier_score": float(brier),
        "actual_late_rate": float(base_rate),
        "precision_at_high": float(prec),
        "recall_at_high": float(rec),
        "f1_at_high": float(f1),
        "balanced_accuracy_at_high": float(bal_acc),
        "alert_rate_at_high": float(preds_high.mean()),
        "lift_vs_baseline": float(lift),
        "model2_huber_test_mae_hours": float(m2_test_mae),
        "eta_baseline_test_mae_hours": float(eta_test_mae),
    },
    "library_versions": {
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    },
    "final_test_evaluated_once": True,
}

with open(CONFIG_PATH, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2, ensure_ascii=False)

# ------------------------------------------------------------------
# 7. TAMPILKAN RINGKASAN
# ------------------------------------------------------------------
print("\n" + "=" * 72)
print("FINAL TEST RESULTS (ONE-TIME EVALUATION)")
print("=" * 72)
print(f"Final test rows       : {len(final_test)}")
print(f"Actual late rate      : {base_rate:.4f}")
print(f"Mean predicted prob   : {probs.mean():.4f}")
print(f"PR-AUC                : {pr_auc:.4f} (vs baseline late rate {base_rate:.4f})")
print(f"ROC-AUC               : {roc_auc:.4f}")
print(f"Brier score           : {brier:.4f}")
print(f"\nThreshold HIGH = {THRESHOLD_HIGH:.2f}:")
print(f"  Alert rate          : {preds_high.mean():.4f}")
print(f"  Precision           : {prec:.4f} (lift={lift:.2f}x)")
print(f"  Recall              : {rec:.4f}")
print(f"  F1-score            : {f1:.4f}")
print(f"  Balanced accuracy   : {bal_acc:.4f}")
print(f"  Confusion matrix    : TP={tp}, FP={fp}, FN={fn}, TN={tn}")
print(f"\nModel 2 Huber MAE     : {m2_test_mae:.4f} jam (vs ETA baseline {eta_test_mae:.4f} jam)")
print(f"Model 2 Huber RMSE    : {m2_test_rmse:.4f} jam")

print("\nPERFORMA PER BULAN (FINAL TEST)")
print(monthly_df.round(4).to_string(index=False))

print("\nDISTRIBUSI TIER RISIKO (FINAL TEST)")
print(tier_df.round(4).to_string(index=False))

print("\nArtefak tersimpan di:", FINAL_DIR)
print("Script ini terkunci agar final test tidak dievaluasi ulang.")