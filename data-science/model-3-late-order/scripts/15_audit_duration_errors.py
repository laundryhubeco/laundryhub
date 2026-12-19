
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "experiments" / "duration_regression" / "reports"
METRIC_DIR = ROOT / "experiments" / "duration_regression" / "metrics"

path = REPORT_DIR / "ridge_validation_predictions.csv"
df = pd.read_csv(path)

df["received_at"] = pd.to_datetime(
    df["received_at"], format="mixed", utc=True
)

df["error"] = (
    df["predicted_duration_hours"]
    - df["actual_duration_hours"]
)

df["absolute_error"] = df["error"].abs()

df["error_direction"] = np.where(
    df["error"] > 0,
    "Overprediction",
    np.where(df["error"] < 0, "Underprediction", "Exact")
)

# =====================================================
# 1. OVERALL ERROR
# =====================================================

print("\n===== OVERALL ERROR =====")

overall = pd.DataFrame([{
    "rows": len(df),
    "MAE": df["absolute_error"].mean(),
    "RMSE": np.sqrt((df["error"] ** 2).mean()),
    "mean_error": df["error"].mean(),
    "median_error": df["error"].median(),
    "p90_absolute_error": df["absolute_error"].quantile(0.90),
    "p95_absolute_error": df["absolute_error"].quantile(0.95),
    "max_absolute_error": df["absolute_error"].max(),
}])

print(overall.round(3).to_string(index=False))

# =====================================================
# 2. ERROR DIRECTION
# =====================================================

print("\n===== ERROR DIRECTION =====")

direction = (
    df["error_direction"]
    .value_counts()
    .rename_axis("direction")
    .reset_index(name="count")
)

direction["percentage"] = (
    direction["count"] / len(df) * 100
)

print(direction.round(2).to_string(index=False))

# =====================================================
# 3. ERROR BY SERVICE
# =====================================================

print("\n===== ERROR BY SERVICE =====")

service_summary = (
    df.groupby("service_name")
    .agg(
        orders=("order_code", "count"),
        actual_mean=("actual_duration_hours", "mean"),
        predicted_mean=("predicted_duration_hours", "mean"),
        MAE=("absolute_error", "mean"),
        mean_error=("error", "mean"),
    )
    .reset_index()
    .sort_values("MAE", ascending=False)
)

print(service_summary.round(3).to_string(index=False))

service_summary.to_csv(
    METRIC_DIR / "ridge_error_by_service.csv",
    index=False
)

# =====================================================
# 4. ERROR BY ACTUAL DURATION
# =====================================================

print("\n===== ERROR BY ACTUAL DURATION =====")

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

df["duration_group"] = pd.cut(
    df["actual_duration_hours"],
    bins=bins,
    labels=labels,
    include_lowest=True,
    right=True
)

duration_summary = (
    df.groupby("duration_group", observed=False)
    .agg(
        orders=("order_code", "count"),
        MAE=("absolute_error", "mean"),
        mean_error=("error", "mean"),
        actual_mean=("actual_duration_hours", "mean"),
        predicted_mean=("predicted_duration_hours", "mean"),
    )
    .reset_index()
)

print(duration_summary.round(3).to_string(index=False))

duration_summary.to_csv(
    METRIC_DIR / "ridge_error_by_duration.csv",
    index=False
)

# =====================================================
# 5. ERROR OVER TIME
# =====================================================

print("\n===== ERROR OVER TIME =====")

df["month"] = df["received_at"].dt.strftime("%Y-%m")

monthly = (
    df.groupby("month")
    .agg(
        orders=("order_code", "count"),
        MAE=("absolute_error", "mean"),
        mean_error=("error", "mean"),
    )
    .reset_index()
)

print(monthly.round(3).to_string(index=False))

monthly.to_csv(
    METRIC_DIR / "ridge_error_by_month.csv",
    index=False
)

# =====================================================
# 6. WORST PREDICTIONS
# =====================================================

print("\n===== 20 ERROR TERBESAR =====")

worst = df.sort_values(
    "absolute_error",
    ascending=False
).head(20)

print(
    worst[
        [
            "order_code",
            "service_name",
            "actual_duration_hours",
            "predicted_duration_hours",
            "error",
            "absolute_error",
        ]
    ].round(3).to_string(index=False)
)

worst.to_csv(
    REPORT_DIR / "ridge_worst_validation_predictions.csv",
    index=False
)

# =====================================================
# 7. SAVE OVERALL SUMMARY
# =====================================================

overall.to_csv(
    METRIC_DIR / "ridge_validation_error_summary.csv",
    index=False
)

print("\n===== AUDIT SELESAI =====")
print("Validation predictions tidak diubah.")
print("Test tidak digunakan.")
print("Output:", METRIC_DIR)
