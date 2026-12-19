from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"
OUT_DIR = ROOT / "experiments" / "duration_model2_oof_evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("MODEL 2 - OOF DURATION EVALUATION")
print("=" * 65)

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

data["actual_completion_hours"] = (
    data["completed_at"] - data["received_at"]
).dt.total_seconds() / 3600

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

received_wib = data["received_at"].dt.tz_convert("Asia/Jakarta")
data["day_of_week"] = received_wib.dt.day_of_week
data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
data["received_hour_wib"] = received_wib.dt.hour
data["month"] = received_wib.dt.strftime("%Y-%m")

FEATURES = [
    "service_name",
    "day_of_week",
    "is_weekend",
    "received_hour_wib",
]

def build_model():
    preprocessor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         ["service_name"]),
        ("numerical", "passthrough",
         ["day_of_week", "is_weekend", "received_hour_wib"]),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LinearRegression()),
    ])

def calculate_metrics(group, label):
    actual = group["actual_completion_hours"].to_numpy()
    predicted = group["predicted_completion_hours"].to_numpy()
    errors = predicted - actual
    absolute_errors = np.abs(errors)

    return {
        "period": label,
        "n": len(group),
        "actual_mean_hours": np.mean(actual),
        "predicted_mean_hours": np.mean(predicted),
        "mae_hours": mean_absolute_error(actual, predicted),
        "rmse_hours": np.sqrt(mean_squared_error(actual, predicted)),
        "r2": r2_score(actual, predicted),
        "bias_hours": np.mean(errors),
        "median_absolute_error_hours": np.median(absolute_errors),
        "within_6h_pct": np.mean(absolute_errors <= 6) * 100,
        "within_12h_pct": np.mean(absolute_errors <= 12) * 100,
        "within_24h_pct": np.mean(absolute_errors <= 24) * 100,
    }

# Reconstruct monthly OOF predictions using the exact cutoff
data = data.sort_values("received_at").reset_index(drop=True)
data["predicted_completion_hours"] = np.nan
audit = []

for month in sorted(data["month"].unique()):
    month_start = (
        pd.Period(month, freq="M")
        .start_time
        .tz_localize("Asia/Jakarta")
        .tz_convert("UTC")
    )

    train = data[
        (data["completed_at"] < month_start)
        & (data["received_at"] < month_start)
    ]

    predict = data[data["month"] == month]

    if len(train) < 30:
        audit.append({
            "month": month,
            "n_train": len(train),
            "n_predict": len(predict),
            "status": "SKIPPED",
        })
        continue

    model = build_model()
    model.fit(train[FEATURES], train["actual_completion_hours"])

    predictions = model.predict(predict[FEATURES])

    data.loc[
        predict.index, "predicted_completion_hours"
    ] = predictions

    audit.append({
        "month": month,
        "n_train": len(train),
        "n_predict": len(predict),
        "training_cutoff_utc": str(month_start),
        "latest_training_completion_utc": str(train["completed_at"].max()),
        "status": "OK",
    })

    print(
        f"{month}: train={len(train)}, predict={len(predict)}"
    )

# Keep only rows with genuine OOF predictions
oof = data[data["predicted_completion_hours"].notna()].copy()

if oof.empty:
    raise ValueError("Tidak ada prediksi OOF yang berhasil dibuat.")

# Per-month and pooled metrics
results = []

for month, group in oof.groupby("month", sort=True):
    results.append(calculate_metrics(group, month))

results.append(calculate_metrics(oof, "OVERALL"))

metrics = pd.DataFrame(results)
audit_df = pd.DataFrame(audit)

# Save separate evaluation artifacts
metrics.to_csv(OUT_DIR / "duration_oof_metrics.csv", index=False)
audit_df.to_csv(OUT_DIR / "duration_oof_audit.csv", index=False)

oof[[
    "id",
    "month",
    "actual_completion_hours",
    "predicted_completion_hours",
]].to_csv(OUT_DIR / "duration_oof_predictions.csv", index=False)

print("\n" + "=" * 65)
print("DURATION OOF METRICS")
print("=" * 65)
print(metrics.round(4).to_string(index=False))

print("\nOOF ROWS:", len(oof))
print("SKIPPED ROWS:", len(data) - len(oof))
print("\nResults saved to:", OUT_DIR)
