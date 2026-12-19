from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]

EXP = ROOT / "experiments"
INPUT = EXP / "duration_model2_oof_evaluation" / "duration_oof_predictions.csv"
ORDERS = REPO / "data-science" / "dataset" / "orders_supabase.csv"
OUT = EXP / "duration_model2_oof_evaluation"

oof = pd.read_csv(INPUT)
orders = pd.read_csv(ORDERS)

for col in ["received_at", "estimated_completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col], format="mixed", errors="coerce", utc=True
    )

orders["eta_duration_hours"] = (
    orders["estimated_completed_at"] - orders["received_at"]
).dt.total_seconds() / 3600

data = oof.merge(
    orders[["id", "eta_duration_hours"]],
    on="id",
    how="left",
    validate="one_to_one",
)

data = data.dropna(
    subset=[
        "actual_completion_hours",
        "predicted_completion_hours",
        "eta_duration_hours",
    ]
).copy()

def evaluate(group, period):
    actual = group["actual_completion_hours"]
    results = {"period": period, "n": len(group)}

    for name, col in [
        ("model2", "predicted_completion_hours"),
        ("eta", "eta_duration_hours"),
    ]:
        pred = group[col]
        results[f"{name}_mae"] = mean_absolute_error(actual, pred)
        results[f"{name}_rmse"] = np.sqrt(
            mean_squared_error(actual, pred)
        )
        results[f"{name}_r2"] = r2_score(actual, pred)

    results["mae_improvement_pct"] = (
        (results["eta_mae"] - results["model2_mae"])
        / results["eta_mae"] * 100
    )

    return results

rows = [
    evaluate(group, month)
    for month, group in data.groupby("month", sort=True)
]
rows.append(evaluate(data, "OVERALL"))

metrics = pd.DataFrame(rows)
metrics.to_csv(OUT / "duration_model2_vs_eta.csv", index=False)

data["absolute_error"] = (
    data["predicted_completion_hours"]
    - data["actual_completion_hours"]
).abs()

top_errors = data.nlargest(10, "absolute_error")[
    [
        "id", "month", "actual_completion_hours",
        "predicted_completion_hours", "eta_duration_hours",
        "absolute_error",
    ]
]
top_errors.to_csv(OUT / "duration_model2_top_errors.csv", index=False)

print("=" * 70)
print("MODEL 2 OOF VS ETA BASELINE")
print("=" * 70)
print(metrics.round(4).to_string(index=False))

print("\nTOP 10 MODEL 2 ERRORS")
print(top_errors.round(2).to_string(index=False))

print("\nSaved to:", OUT)

