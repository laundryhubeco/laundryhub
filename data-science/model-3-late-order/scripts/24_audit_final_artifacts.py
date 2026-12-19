
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

# =========================================================
# 1. PATH
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

FINAL_DIR = (
    ROOT / "experiments" / "duration_regression" / "final_test_22"
)

MODEL_PATH = FINAL_DIR / "models" / "final_duration_ridge.joblib"
CONFIG_PATH = FINAL_DIR / "models" / "final_model_config.json"
PREDICTION_PATH = FINAL_DIR / "reports" / "final_test_predictions.csv"
METRIC_PATH = FINAL_DIR / "metrics" / "final_test_metrics.csv"

AUDIT_DIR = FINAL_DIR / "audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# 2. VALIDASI FILE
# =========================================================

required_files = [
    MODEL_PATH,
    CONFIG_PATH,
    PREDICTION_PATH,
    METRIC_PATH,
]

for path in required_files:
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")

print("===== FILE CHECK =====")

for path in required_files:
    print(f"{path.name}: OK ({path.stat().st_size} bytes)")

# =========================================================
# 3. LOAD MODEL DAN KONFIGURASI
# =========================================================

model = joblib.load(MODEL_PATH)

with open(CONFIG_PATH, encoding="utf-8") as f:
    config = json.load(f)

metrics = pd.read_csv(METRIC_PATH)
predictions = pd.read_csv(PREDICTION_PATH)

assert config["model"] == "Ridge Regression"
assert config["experiment"] == "cyclic_log_combined"
assert config["alpha"] == 1.0
assert config["training_rows_eligible"] == 3853
assert config["test_rows"] == 684
assert config["test_evaluation_count"] == 1

print("\n===== MODEL CHECK =====")
print("Model loaded:", type(model).__name__)
print("Experiment:", config["experiment"])
print("Alpha:", config["alpha"])
print("Training rows:", config["training_rows_eligible"])
print("Test rows:", config["test_rows"])

# =========================================================
# 4. STRUKTUR PREDIKSI
# =========================================================

required_columns = [
    "order_code",
    "received_at",
    "service_name",
    "actual_duration_hours",
    "predicted_duration_hours",
    "error_hours",
    "absolute_error_hours",
]

missing_columns = [
    col for col in required_columns
    if col not in predictions.columns
]

if missing_columns:
    raise ValueError(f"Kolom hilang: {missing_columns}")

assert len(predictions) == 684
assert predictions["order_code"].is_unique

print("\n===== PREDICTION DATA CHECK =====")
print("Rows:", len(predictions))
print("Duplicate order codes:", predictions["order_code"].duplicated().sum())
print("Missing values:")
print(predictions[required_columns].isna().sum())

# =========================================================
# 5. RENTANG PREDIKSI
# =========================================================

pred = predictions["predicted_duration_hours"]
actual = predictions["actual_duration_hours"]
error = predictions["error_hours"]

distribution = pd.DataFrame([
    {
        "variable": "actual_duration_hours",
        "min": actual.min(),
        "p05": actual.quantile(0.05),
        "median": actual.median(),
        "mean": actual.mean(),
        "p95": actual.quantile(0.95),
        "max": actual.max(),
    },
    {
        "variable": "predicted_duration_hours",
        "min": pred.min(),
        "p05": pred.quantile(0.05),
        "median": pred.median(),
        "mean": pred.mean(),
        "p95": pred.quantile(0.95),
        "max": pred.max(),
    },
])

distribution.to_csv(
    AUDIT_DIR / "final_prediction_distribution.csv",
    index=False,
)

print("\n===== DURATION DISTRIBUTION =====")
print(distribution.round(4).to_string(index=False))

# =========================================================
# 6. NILAI PREDIKSI TIDAK WAJAR
# =========================================================

invalid_prediction = predictions[
    (~np.isfinite(pred))
    | (pred <= 0)
].copy()

extreme_prediction = predictions[
    pred > 120
].copy()

invalid_prediction.to_csv(
    AUDIT_DIR / "invalid_predictions.csv",
    index=False,
)

extreme_prediction.to_csv(
    AUDIT_DIR / "extreme_predictions_over_120h.csv",
    index=False,
)

print("\n===== PREDICTION VALIDITY =====")
print("Non-positive/non-finite predictions:", len(invalid_prediction))
print("Predictions above 120 hours:", len(extreme_prediction))

# =========================================================
# 7. ERROR TERBESAR
# =========================================================

largest_errors = predictions.sort_values(
    "absolute_error_hours",
    ascending=False,
).head(20)

largest_errors.to_csv(
    AUDIT_DIR / "top_20_largest_errors.csv",
    index=False,
)

print("\n===== TOP 10 LARGEST ERRORS =====")
print(
    largest_errors.head(10)[
        [
            "order_code",
            "service_name",
            "actual_duration_hours",
            "predicted_duration_hours",
            "error_hours",
        ]
    ].round(3).to_string(index=False)
)

# =========================================================
# 8. AUDIT ERROR BERDASARKAN DURASI AKTUAL
# =========================================================

bins = [0, 24, 36, 48, 60, 72, 96, 120, np.inf]
labels = [
    "0-24",
    "24-36",
    "36-48",
    "48-60",
    "60-72",
    "72-96",
    "96-120",
    ">120",
]

predictions["actual_duration_group"] = pd.cut(
    predictions["actual_duration_hours"],
    bins=bins,
    labels=labels,
    right=False,
)

group_audit = (
    predictions.groupby(
        "actual_duration_group",
        observed=False,
    )
    .agg(
        n=("order_code", "count"),
        actual_mean=("actual_duration_hours", "mean"),
        predicted_mean=("predicted_duration_hours", "mean"),
        MAE=("absolute_error_hours", "mean"),
        mean_error=("error_hours", "mean"),
    )
    .reset_index()
)

group_audit.to_csv(
    AUDIT_DIR / "final_error_by_duration_group.csv",
    index=False,
)

print("\n===== ERROR BY ACTUAL DURATION =====")
print(group_audit.round(4).to_string(index=False))

# =========================================================
# 9. VERIFIKASI KONSISTENSI ARTEFAK
# =========================================================

stored_mae = float(metrics.loc[0, "MAE"])
stored_rmse = float(metrics.loc[0, "RMSE"])
stored_r2 = float(metrics.loc[0, "R2"])

assert np.isfinite(stored_mae)
assert np.isfinite(stored_rmse)
assert np.isfinite(stored_r2)

assert np.allclose(
    predictions["absolute_error_hours"],
    predictions["error_hours"].abs(),
    atol=1e-8,
)

print("\n===== STORED FINAL METRICS =====")
print("MAE:", stored_mae)
print("RMSE:", stored_rmse)
print("R2:", stored_r2)

# =========================================================
# 10. FINAL STATUS
# =========================================================

print("\n===== AUDIT SUMMARY =====")
print("Model artifact: VALID")
print("Configuration: VALID")
print("Prediction rows: VALID")
print("Prediction duplicates: NONE" if predictions["order_code"].is_unique
      else "DUPLICATES FOUND")
print("Non-positive predictions:", len(invalid_prediction))
print("Extreme predictions >120h:", len(extreme_prediction))
print("Test model was not retrained.")
print("Stored test metrics were not recalculated.")
print("Audit output:", AUDIT_DIR)
