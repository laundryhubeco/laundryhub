
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score,
    balanced_accuracy_score,
)

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"

OUT_DIR = ROOT / "experiments" / "customer_history_temporal_cv"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
C_VALUE = 100
THRESHOLD = 0.50
N_FOLDS = 5

print("=" * 60)
print("CUSTOMER HISTORY - TEMPORAL CROSS VALIDATION")
print("=" * 60)

# 1. Load data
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
].copy()

data["late"] = (
    data["completed_at"] > data["estimated_completed_at"]
).astype(int)

# 2. Item features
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
data["received_hour"] = received_wib.dt.hour
data["received_dayofweek"] = received_wib.dt.day_of_week

data = data.sort_values("received_at").reset_index(drop=True)

# 3. Customer history features
# Hanya pesanan yang sudah selesai sebelum pesanan baru diterima.
data["customer_previous_orders"] = 0
data["customer_previous_late_rate"] = 0.0

for customer_id, group in data.groupby("customer_id"):
    if pd.isna(customer_id):
        continue

    completed_ns = (
        group["completed_at"].astype("int64").to_numpy()
    )
    received_ns = (
        group["received_at"].astype("int64").to_numpy()
    )

    late_values = group["late"].to_numpy()

    sort_idx = np.argsort(completed_ns)
    completed_ns = completed_ns[sort_idx]
    late_values = late_values[sort_idx]

    cumulative_late = np.concatenate([
        [0], np.cumsum(late_values)
    ])

    previous_count = np.searchsorted(
        completed_ns, received_ns, side="left"
    )

    previous_late = cumulative_late[previous_count]

    previous_rate = np.divide(
        previous_late,
        previous_count,
        out=np.zeros(len(group), dtype=float),
        where=previous_count > 0,
    )

    data.loc[group.index, "customer_previous_orders"] = previous_count
    data.loc[group.index, "customer_previous_late_rate"] = previous_rate

BASE_NUMERIC = [
    "received_hour",
    "received_dayofweek",
    "quantity",
    "unit_price",
    "total_amount",
]

CUSTOMER_NUMERIC = BASE_NUMERIC + [
    "customer_previous_orders",
    "customer_previous_late_rate",
]

print("\nDATA SUMMARY")
print("Rows:", len(data))
print("Late rate:", round(data["late"].mean(), 4))
print("Customers:", data["customer_id"].nunique())
print(
    "Orders with previous customer history:",
    int((data["customer_previous_orders"] > 0).sum()),
)

# 4. Temporal CV
development_rows = int(len(data) * 0.70)
development_data = data.iloc[:development_rows].copy()

validation_rows = development_rows // (N_FOLDS + 1)
initial_training_rows = development_rows - N_FOLDS * validation_rows

def build_model(numeric_features):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, ["service_name"]),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=C_VALUE,
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])

FEATURE_SETS = {
    "baseline_with_service": BASE_NUMERIC,
    "with_customer_history": CUSTOMER_NUMERIC,
}

fold_results = []
prediction_outputs = []

for fold in range(N_FOLDS):
    train_end = initial_training_rows + fold * validation_rows
    validation_end = train_end + validation_rows

    train_initial = development_data.iloc[:train_end].copy()
    validation_data = development_data.iloc[
        train_end:validation_end
    ].copy()

    cutoff = train_initial["received_at"].max()

    train_data = train_initial[
        train_initial["completed_at"] <= cutoff
    ].copy()

    y_train = train_data["late"]
    y_val = validation_data["late"]

    if y_train.nunique() < 2 or y_val.nunique() < 2:
        raise ValueError(f"Fold {fold + 1}: hanya satu kelas.")

    print(f"\nFOLD {fold + 1}")
    print("Training:", len(train_data), "| Validation:", len(validation_data))

    for name, features in FEATURE_SETS.items():
        model = build_model(features)
        model.fit(train_data[features + ["service_name"]], y_train)

        probabilities = model.predict_proba(
            validation_data[features + ["service_name"]]
        )[:, 1]

        predictions = (probabilities >= THRESHOLD).astype(int)

        metrics = {
            "fold": fold + 1,
            "feature_set": name,
            "pr_auc": average_precision_score(y_val, probabilities),
            "roc_auc": roc_auc_score(y_val, probabilities),
            "f1": f1_score(y_val, predictions, zero_division=0),
            "precision": precision_score(y_val, predictions, zero_division=0),
            "recall": recall_score(y_val, predictions, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y_val, predictions),
        }

        fold_results.append(metrics)

        print(
            f"{name}: PR-AUC={metrics['pr_auc']:.4f}, "
            f"ROC-AUC={metrics['roc_auc']:.4f}, "
            f"F1={metrics['f1']:.4f}"
        )

        prediction_outputs.append(pd.DataFrame({
            "fold": fold + 1,
            "feature_set": name,
            "order_id": validation_data["id"].values,
            "actual_late": y_val.values,
            "probability": probabilities,
            "predicted_late": predictions,
        }))

# 5. Save and compare
fold_df = pd.DataFrame(fold_results)
fold_df.to_csv(OUT_DIR / "customer_history_fold_metrics.csv", index=False)

summary = (
    fold_df.groupby("feature_set")
    .agg(
        mean_pr_auc=("pr_auc", "mean"),
        std_pr_auc=("pr_auc", "std"),
        mean_roc_auc=("roc_auc", "mean"),
        mean_f1=("f1", "mean"),
        mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean"),
        mean_balanced_accuracy=("balanced_accuracy", "mean"),
    )
    .reset_index()
)

summary.to_csv(OUT_DIR / "customer_history_summary.csv", index=False)

predictions = pd.concat(prediction_outputs, ignore_index=True)
predictions.to_csv(
    OUT_DIR / "customer_history_predictions.csv", index=False
)

pivot = fold_df.pivot(
    index="fold", columns="feature_set", values="pr_auc"
)

difference = (
    pivot["with_customer_history"]
    - pivot["baseline_with_service"]
)

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(summary.round(4).to_string(index=False))

print("\nPR-AUC DIFFERENCE PER FOLD")
print(difference.round(4).to_string())

print("\nImproved folds:", int((difference > 0).sum()), "/", N_FOLDS)
print("Mean PR-AUC improvement:", round(difference.mean(), 4))

print("\nResults saved to:", OUT_DIR)
print("Final test was NOT used.")


