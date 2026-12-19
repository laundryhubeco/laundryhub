from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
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

MODEL_DIR = ROOT / "models"
METRIC_DIR = ROOT / "results/metrics"
REPORT_DIR = ROOT / "results/reports"

for folder in [MODEL_DIR, METRIC_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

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

# Label sementara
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

# Gunakan hari dalam seminggu sebagai fitur waktu.
# is_weekend tidak disertakan karena redundan.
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

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:val_end]
y_val = y.iloc[train_end:val_end]

print("===== DATASET =====")
print("Total:", len(df))
print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test disimpan dan tidak digunakan.")

# ==================================================
# 5. PREPROCESSING
# ==================================================

NUMERIC_FEATURES = [
    "received_hour",
    "received_dayofweek",
    "quantity",
    "unit_price",
    "total_amount"
]

CATEGORICAL_FEATURES = ["service_name"]

numeric_lr = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor_lr = ColumnTransformer([
    ("numeric", numeric_lr, NUMERIC_FEATURES),
    ("categorical", categorical, CATEGORICAL_FEATURES)
])

preprocessor_rf = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
    ("categorical", categorical, CATEGORICAL_FEATURES)
])

# ==================================================
# 6. MODELS
# ==================================================

models = {
    "logistic_regression": Pipeline([
        ("preprocessor", preprocessor_lr),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "random_forest": Pipeline([
        ("preprocessor", preprocessor_rf),
        ("classifier", RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ))
    ])
}

# ==================================================
# 7. EVALUATION FUNCTION
# ==================================================

def evaluate_model(model, X_data, y_data, model_name, split_name):
    pred = model.predict(X_data)
    proba = model.predict_proba(X_data)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y_data, pred, labels=[0, 1]
    ).ravel()

    return {
        "model": model_name,
        "dataset": split_name,
        "accuracy": accuracy_score(y_data, pred),
        "precision": precision_score(
            y_data, pred, zero_division=0
        ),
        "recall": recall_score(
            y_data, pred, zero_division=0
        ),
        "f1": f1_score(
            y_data, pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_data, proba),
        "pr_auc": average_precision_score(y_data, proba),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }

# ==================================================
# 8. TRAIN AND VALIDATE
# ==================================================

metrics = []
validation_predictions = []

for name, model in models.items():
    print(f"\n===== TRAINING {name.upper()} =====")

    model.fit(X_train, y_train)

    metrics.append(
        evaluate_model(model, X_train, y_train, name, "train")
    )

    metrics.append(
        evaluate_model(model, X_val, y_val, name, "validation")
    )

    val_probability = model.predict_proba(X_val)[:, 1]
    val_prediction = model.predict(X_val)

    validation_predictions.append(pd.DataFrame({
        "row_index": X_val.index,
        "model": name,
        "actual": y_val.to_numpy(),
        "predicted": val_prediction,
        "probability_late": val_probability
    }))

    joblib.dump(model, MODEL_DIR / f"{name}.joblib")

# ==================================================
# 9. SAVE RESULTS
# ==================================================

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    METRIC_DIR / "baseline_metrics.csv",
    index=False
)

predictions_df = pd.concat(
    validation_predictions,
    ignore_index=True
)

predictions_df.to_csv(
    REPORT_DIR / "validation_predictions.csv",
    index=False
)

print("\n===== HASIL EVALUASI =====")
print(metrics_df.round(4).to_string(index=False))

print("\n===== FILE TERSIMPAN =====")
print(MODEL_DIR)
print(METRIC_DIR / "baseline_metrics.csv")
print(REPORT_DIR / "validation_predictions.csv")

print("\nTraining baseline selesai.")
print("Test set belum digunakan.")

