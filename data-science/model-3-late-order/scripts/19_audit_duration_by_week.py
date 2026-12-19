import pandas as pd
from pathlib import Path

BASE = Path(
    "data-science/model-3-late-order/experiments/duration_regression"
)

path = BASE / "metrics/validation_feature_error_audit.csv"
out = BASE / "metrics"

df = pd.read_csv(path)
df["received_at"] = pd.to_datetime(
    df["received_at"], errors="coerce", utc=True
)

df["week"] = (
    df["received_at"]
    .dt.to_period("W")
    .astype(str)
)

df["error"] = (
    df["predicted_duration_hours"] -
    df["actual_duration_hours"]
)

df["absolute_error"] = df["error"].abs()

weekly = (
    df.groupby("week")
    .agg(
        orders=("order_code", "count"),
        actual_mean=("actual_duration_hours", "mean"),
        actual_median=("actual_duration_hours", "median"),
        predicted_mean=("predicted_duration_hours", "mean"),
        MAE=("absolute_error", "mean"),
        mean_error=("error", "mean"),
    )
    .reset_index()
)

print("\n===== PERUBAHAN DURASI PER MINGGU =====")
print(weekly.round(3).to_string(index=False))

weekly.to_csv(out / "duration_error_by_week.csv", index=False)

service = (
    df.groupby("item_service_name")
    .agg(
        orders=("order_code", "count"),
        actual_mean=("actual_duration_hours", "mean"),
        actual_median=("actual_duration_hours", "median"),
        actual_std=("actual_duration_hours", "std"),
        predicted_mean=("predicted_duration_hours", "mean"),
        MAE=("absolute_error", "mean"),
        mean_error=("error", "mean"),
    )
    .reset_index()
    .sort_values("orders", ascending=False)
)

print("\n===== DISTRIBUSI DURASI PER LAYANAN =====")
print(service.round(3).to_string(index=False))

service.to_csv(out / "duration_error_by_service_detail.csv", index=False)

print("\n===== AUDIT MINGGUAN SELESAI =====")
