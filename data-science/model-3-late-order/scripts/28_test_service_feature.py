from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    balanced_accuracy_score, confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"

OUT_DIR = ROOT / "experiments" / "service_feature_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load data
orders = pd.read_csv(DATA_DIR / "orders_supabase.csv")
items = pd.read_csv(DATA_DIR / "order_items_supabase.csv")

for col in ["received_at", "estimated_completed_at", "completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col], format="mixed", errors="coerce", utc=True
    )

df = orders[
    (orders["data_source"] == "historical")
    & orders["received_at"].notna()
    & orders["completed_at"].notna()
    & orders["estimated_completed_at"].notna()
].copy()

df["late"] = (
    df["completed_at"] > df["estimated_completed_at"]
).astype(int)

# 2. Feature engineering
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

df = df.sort_values("received_at").reset_index(drop=True)

# 3. Temporal split: sama dengan corrected baseline
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = df.iloc[:train_end].copy()
val_df = df.iloc[train_end:val_end].copy()

training_cutoff = train_raw["received_at"].max()

train_df = train_raw[
    train_raw["completed_at"] <= training_cutoff
].copy()

print("\n===== DATA SPLIT =====")
print("Total:", n)
print("Training awal:", len(train_raw))
print("Training tersedia:", len(train_df))
print("Validation:", len(val_df))
print("Test tidak digunakan:", n - val_end)
print("Training cutoff:", training_cutoff)

# 4. Dua konfigurasi fitur
base_numeric = [
    "received_hour",
    "received_dayofweek",
    "quantity",
    "unit_price",
    "total_amount"
]

feature_configs = {
    "baseline_no_service": {
        "numeric": base_numeric,
        "categorical": []
    },
    "baseline_with_service": {
        "numeric": base_numeric,
        "categorical": ["service_name"]
    }
}

y_train = train_df["late"]
y_val = val_df["late"]

results = []
predictions = []

# 5. Training dan evaluasi
for name, config in feature_configs.items():
    numeric_features = config["numeric"]
    categorical_features = config["categorical"]

    transformers = [
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        )
    ]

    if categorical_features:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        ))

    preprocessor = ColumnTransformer(transformers)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=100,
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    X_train = train_df[numeric_features + categorical_features].copy()
    X_val = val_df[numeric_features + categorical_features].copy()

    print(f"\n===== TRAINING {name.upper()} =====")
    model.fit(X_train, y_train)

    for split_name, X_data, y_data in [
        ("train", X_train, y_train),
        ("validation", X_val, y_val)
    ]:
        pred = model.predict(X_data)
        proba = model.predict_proba(X_data)[:, 1]

        tn, fp, fn, tp = confusion_matrix(
            y_data, pred, labels=[0, 1]
        ).ravel()

        results.append({
            "model": name,
            "dataset": split_name,
            "n_samples": len(y_data),
            "accuracy": accuracy_score(y_data, pred),
            "precision": precision_score(y_data, pred, zero_division=0),
            "recall": recall_score(y_data, pred, zero_division=0),
            "f1": f1_score(y_data, pred, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y_data, pred),
            "roc_auc": roc_auc_score(y_data, proba),
            "pr_auc": average_precision_score(y_data, proba),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp
        })

        if split_name == "validation":
            predictions.append(pd.DataFrame({
                "order_code": val_df["order_code"].to_numpy(),
                "received_at": val_df["received_at"].to_numpy(),
                "actual": y_data.to_numpy(),
                "predicted": pred,
                "probability_late": proba,
                "model": name
            }))

# 6. Save outputs
metrics_df = pd.DataFrame(results)
predictions_df = pd.concat(predictions, ignore_index=True)

metrics_df.to_csv(
    OUT_DIR / "service_feature_metrics.csv", index=False
)
predictions_df.to_csv(
    OUT_DIR / "service_feature_validation_predictions.csv",
    index=False
)

print("\n===== HASIL PERBANDINGAN =====")
print(
    metrics_df[metrics_df["dataset"] == "validation"]
    .round(4)
    .to_string(index=False)
)

print("\n===== SELISIH METRIK (SERVICE - BASELINE) =====")
val_metrics = metrics_df[
    metrics_df["dataset"] == "validation"
].set_index("model")

for metric in [
    "pr_auc", "roc_auc", "f1", "precision",
    "recall", "balanced_accuracy"
]:
    difference = (
        val_metrics.loc["baseline_with_service", metric]
        - val_metrics.loc["baseline_no_service", metric]
    )
    print(f"{metric}: {difference:+.4f}")

print("\n===== OUTPUT =====")
print(OUT_DIR)
print("Test set tidak digunakan.")
