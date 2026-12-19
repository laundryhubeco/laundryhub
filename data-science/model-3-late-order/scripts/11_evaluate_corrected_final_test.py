
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    balanced_accuracy_score,
)


# ============================================================
# 1. PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR.parent / "dataset"

ORDERS_PATH = DATA_DIR / "orders_supabase.csv"
ITEMS_PATH = DATA_DIR / "order_items_supabase.csv"

MODEL_PATH = (
    BASE_DIR
    / "experiments"
    / "corrected_tuning"
    / "models"
    / "tuned_logistic_regression_corrected.joblib"
)

OUTPUT_DIR = BASE_DIR / "experiments" / "corrected_tuning" / "metrics"
PREDICTION_DIR = BASE_DIR / "experiments" / "corrected_tuning" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

orders = pd.read_csv(ORDERS_PATH)
items = pd.read_csv(ITEMS_PATH)

model = joblib.load(MODEL_PATH)

print("Model:", MODEL_PATH.name)
print("Classes:", model.classes_)


# ============================================================
# 3. PREPROCESS TIMESTAMPS
# ============================================================

for col in ["received_at", "completed_at", "estimated_completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col],
        format="mixed",
        errors="coerce",
        utc=True
    )

# Gunakan filter yang sama dengan training corrected
data = orders[
    (orders["data_source"] == "historical")
    & orders["received_at"].notna()
    & orders["completed_at"].notna()
    & orders["estimated_completed_at"].notna()
].copy()

# Target: 1 = terlambat, 0 = tidak terlambat
data["late"] = (
    data["completed_at"] > data["estimated_completed_at"]
).astype(int)


# ============================================================
# 4. AGGREGATE ORDER ITEMS
# ============================================================

item_features = (
    items.groupby("order_id")
    .agg(
        quantity=("quantity", "sum"),
        unit_price=("unit_price", "mean"),
        service_name=("service_name_snapshot", "first")
    )
    .reset_index()
)

data = data.merge(
    item_features,
    left_on="id",
    right_on="order_id",
    how="inner",
    validate="one_to_one"
)

# Pastikan urutan kronologis sama dengan training
data = (
    data.sort_values("received_at")
    .reset_index(drop=True)
)


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

received_wib = data["received_at"].dt.tz_convert("Asia/Jakarta")

data["received_hour"] = received_wib.dt.hour
data["received_dayofweek"] = received_wib.dt.day_of_week

FEATURES = [
    "received_hour",
    "received_dayofweek",
    "service_name",
    "quantity",
    "unit_price",
    "total_amount"
]

X = data[FEATURES].copy()
y = data["late"].copy()


# ============================================================
# 6. CHRONOLOGICAL SPLIT
# ============================================================

total_rows = len(data)

train_end = int(total_rows * 0.70)
validation_end = int(total_rows * 0.85)

X_test = X.iloc[validation_end:].copy()
y_test = y.iloc[validation_end:].copy()

test_data = data.iloc[validation_end:].copy()

print("\nDataset split:")
print("Total eligible data:", total_rows)
print("Training initial:", train_end)
print("Validation:", validation_end - train_end)
print("Final test:", len(X_test))

print("\nTest period:")
print("Start:", test_data["received_at"].min())
print("End:", test_data["received_at"].max())

print("\nTest class distribution:")
print(y_test.value_counts())
print("Late rate:", round(y_test.mean(), 4))


# ============================================================
# 7. PREDICTION
# ============================================================

# Model sudah dilatih sebelumnya.
# Tidak ada fit(), retraining, atau tuning di sini.

THRESHOLD = 0.50

y_probability = model.predict_proba(X_test)[:, 1]
y_prediction = (y_probability >= THRESHOLD).astype(int)


# ============================================================
# 8. EVALUATION
# ============================================================

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_prediction,
    labels=[0, 1]
).ravel()

metrics = {
    "model": "Tuned Logistic Regression Corrected",
    "test_rows": len(y_test),
    "test_late_rate": y_test.mean(),
    "threshold": THRESHOLD,
    "accuracy": accuracy_score(y_test, y_prediction),
    "balanced_accuracy": balanced_accuracy_score(y_test, y_prediction),
    "precision": precision_score(y_test, y_prediction, zero_division=0),
    "recall": recall_score(y_test, y_prediction, zero_division=0),
    "f1": f1_score(y_test, y_prediction, zero_division=0),
    "roc_auc": roc_auc_score(y_test, y_probability),
    "pr_auc": average_precision_score(y_test, y_probability),
    "tn": tn,
    "fp": fp,
    "fn": fn,
    "tp": tp,
}

metrics_df = pd.DataFrame([metrics])

print("\nFINAL TEST METRICS")
print(metrics_df.T.to_string(header=False))


# ============================================================
# 9. SAVE RESULTS
# ============================================================

metrics_path = OUTPUT_DIR / "corrected_final_test_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)

predictions = pd.DataFrame({
    "order_id": test_data["id"].values,
    "received_at": test_data["received_at"].values,
    "actual_late": y_test.values,
    "predicted_probability": y_probability,
    "predicted_late": y_prediction,
    "threshold": THRESHOLD
})

prediction_path = (
    PREDICTION_DIR / "corrected_final_test_predictions.csv"
)

predictions.to_csv(prediction_path, index=False)

print("\nSaved:")
print(metrics_path)
print(prediction_path)
