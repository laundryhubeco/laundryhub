from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# ==================================================
# 1. PATH
# ==================================================

ROOT = Path("data-science/model-3-late-order")
DATA = Path("data-science/dataset")

MODEL_PATH = ROOT / "models/tuned_logistic_regression.joblib"
METRIC_PATH = ROOT / "results/metrics/final_test_metrics.csv"
PREDICTION_PATH = ROOT / "results/reports/final_test_predictions.csv"

METRIC_PATH.parent.mkdir(parents=True, exist_ok=True)
PREDICTION_PATH.parent.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.50

# ==================================================
# 2. LOAD DATA
# ==================================================

orders = pd.read_csv(DATA / "orders_supabase.csv")
items = pd.read_csv(DATA / "order_items_supabase.csv")

for col in ["received_at", "estimated_completed_at", "completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col],
        format="mixed",
        errors="coerce",
        utc=True
    )

df = orders[
    (orders["data_source"] == "historical")
    & orders["completed_at"].notna()
    & orders["estimated_completed_at"].notna()
].copy()

# Label sementara, konsisten dengan eksperimen sebelumnya
df["late"] = (
    df["completed_at"] > df["estimated_completed_at"]
).astype(int)

# ==================================================
# 3. FEATURE ENGINEERING
# ==================================================

item_features = items.groupby("order_id").agg(
    quantity=("quantity", "sum"),
    unit_price=("unit_price", "mean"),
    service_name=("service_name_snapshot", "first")
).reset_index()

df = df.merge(
    item_features,
    left_on="id",
    right_on="order_id",
    how="left",
    validate="one_to_one"
)

received_wib = df["received_at"].dt.tz_convert("Asia/Jakarta")

df["received_hour"] = received_wib.dt.hour
df["received_dayofweek"] = received_wib.dt.day_of_week

FEATURES = [
    "received_hour",
    "received_dayofweek",
    "service_name",
    "quantity",
    "unit_price",
    "total_amount"
]

TARGET = "late"

df = df.sort_values("received_at").reset_index(drop=True)

X = df[FEATURES].copy()
y = df[TARGET].copy()

# ==================================================
# 4. CHRONOLOGICAL SPLIT
# ==================================================

n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_test = X.iloc[val_end:]
y_test = y.iloc[val_end:]

test_info = df.iloc[val_end:]

print("===== FINAL TEST DATASET =====")
print("Total dataset:", n)
print("Test rows:", len(X_test))
print("Test awal:", test_info["received_at"].min())
print("Test akhir:", test_info["received_at"].max())
print("Test late rate:", round(y_test.mean(), 4))

# ==================================================
# 5. LOAD SELECTED MODEL
# ==================================================

model = joblib.load(MODEL_PATH)

print("\nModel:", MODEL_PATH)
print("Threshold:", THRESHOLD)

# ==================================================
# 6. FINAL TEST PREDICTION
# ==================================================

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= THRESHOLD
).astype(int)

# ==================================================
# 7. FINAL METRICS
# ==================================================

tn, fp, fn, tp = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
).ravel()

metrics = {
    "model": "tuned_logistic_regression",
    "threshold": THRESHOLD,
    "test_size": len(y_test),
    "baseline_pr_auc": y_test.mean(),
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(
        y_test, predictions, zero_division=0
    ),
    "recall": recall_score(
        y_test, predictions, zero_division=0
    ),
    "f1": f1_score(
        y_test, predictions, zero_division=0
    ),
    "roc_auc": roc_auc_score(y_test, probabilities),
    "pr_auc": average_precision_score(y_test, probabilities),
    "true_positive": int(tp),
    "false_negative": int(fn),
    "false_positive": int(fp),
    "true_negative": int(tn)
}

metrics_df = pd.DataFrame([metrics])

metrics_df.to_csv(
    METRIC_PATH,
    index=False
)

# ==================================================
# 8. SAVE TEST PREDICTIONS
# ==================================================

prediction_df = pd.DataFrame({
    "row_index": X_test.index,
    "actual": y_test.to_numpy(),
    "predicted": predictions,
    "probability_late": probabilities,
    "threshold": THRESHOLD
})

prediction_df.to_csv(
    PREDICTION_PATH,
    index=False
)

# ==================================================
# 9. DISPLAY RESULTS
# ==================================================

print("\n===== FINAL TEST METRICS =====")
print(metrics_df.round(4).to_string(index=False))

print("\n===== CONFUSION MATRIX =====")
print("True Negative :", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive :", tp)

print("\n===== SAVED FILES =====")
print(METRIC_PATH)
print(PREDICTION_PATH)

print("\nFinal test evaluation selesai.")
print("Test set hanya digunakan untuk evaluasi final.")
