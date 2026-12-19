
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR.parent / "dataset"

ORDERS_PATH = DATA_DIR / "orders_supabase.csv"
ITEMS_PATH = DATA_DIR / "order_items_supabase.csv"

EXPERIMENT_DIR = BASE_DIR / "experiments" / "workload_features"

METRIC_DIR = EXPERIMENT_DIR / "metrics"
REPORT_DIR = EXPERIMENT_DIR / "reports"
MODEL_DIR = EXPERIMENT_DIR / "models"

for folder in [METRIC_DIR, REPORT_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
THRESHOLD = 0.50


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 65)
print("MODEL 3 - WORKLOAD FEATURE ABLATION TEST")
print("=" * 65)

orders = pd.read_csv(ORDERS_PATH)
items = pd.read_csv(ITEMS_PATH)

for col in [
    "received_at",
    "estimated_completed_at",
    "completed_at",
]:
    orders[col] = pd.to_datetime(
        orders[col],
        format="mixed",
        errors="coerce",
        utc=True,
    )

orders = orders[
    (orders["data_source"] == "historical")
    & orders["received_at"].notna()
].copy()


# ============================================================
# 3. AGGREGATE ORDER ITEMS
# ============================================================

item_features = (
    items.groupby("order_id")
    .agg(
        quantity=("quantity", "sum"),
        unit_price=("unit_price", "mean"),
        service_name=("service_name_snapshot", "first"),
    )
    .reset_index()
)

data = orders.merge(
    item_features,
    left_on="id",
    right_on="order_id",
    how="inner",
    validate="one_to_one",
)

data = data.sort_values("received_at").reset_index(drop=True)


# ============================================================
# 4. WORKLOAD FEATURE ENGINEERING
# ============================================================

timestamps = data["received_at"].astype("int64").to_numpy()
quantities = data["quantity"].to_numpy(dtype=float)

quantity_prefix = np.concatenate([
    [0.0],
    np.cumsum(quantities),
])


def calculate_global_workload(window_hours):

    window_ns = int(
        window_hours * 60 * 60 * 1_000_000_000
    )

    left = np.searchsorted(
        timestamps,
        timestamps - window_ns,
        side="left",
    )

    right = np.searchsorted(
        timestamps,
        timestamps,
        side="left",
    )

    order_count = right - left

    quantity_total = (
        quantity_prefix[right] - quantity_prefix[left]
    )

    return order_count, quantity_total


data["orders_received_last_6h"], _ = (
    calculate_global_workload(6)
)

(
    data["orders_received_last_24h"],
    data["quantity_received_last_24h"],
) = calculate_global_workload(24)


same_service_counts = np.zeros(len(data), dtype=int)

for service_name, group in data.groupby(
    "service_name",
    sort=False,
):

    positions = group.index.to_numpy()
    service_timestamps = timestamps[positions]

    window_ns = 24 * 60 * 60 * 1_000_000_000

    left = np.searchsorted(
        service_timestamps,
        service_timestamps - window_ns,
        side="left",
    )

    right = np.searchsorted(
        service_timestamps,
        service_timestamps,
        side="left",
    )

    same_service_counts[positions] = right - left


data["same_service_orders_last_24h"] = same_service_counts


# ============================================================
# 5. TARGET AND TIME FEATURES
# ============================================================

data = data.dropna(
    subset=[
        "completed_at",
        "estimated_completed_at",
    ]
).copy()

data["late"] = (
    data["completed_at"] > data["estimated_completed_at"]
).astype(int)

received_wib = data["received_at"].dt.tz_convert(
    "Asia/Jakarta"
)

data["received_hour"] = received_wib.dt.hour
data["received_dayofweek"] = received_wib.dt.day_of_week


# ============================================================
# 6. FEATURE SETS
# ============================================================

BASE_NUMERIC = [
    "received_hour",
    "received_dayofweek",
    "quantity",
    "unit_price",
    "total_amount",
]

WORKLOAD_NUMERIC = [
    "orders_received_last_6h",
    "orders_received_last_24h",
    "quantity_received_last_24h",
    "same_service_orders_last_24h",
]

CATEGORICAL = ["service_name"]

FEATURE_SETS = {
    "base_features": BASE_NUMERIC + CATEGORICAL,

    "workload_features": (
        BASE_NUMERIC + WORKLOAD_NUMERIC + CATEGORICAL
    ),
}


# ============================================================
# 7. CHRONOLOGICAL SPLIT
# ============================================================

data = data.sort_values("received_at").reset_index(drop=True)

total_rows = len(data)

train_end = int(total_rows * 0.70)
validation_end = int(total_rows * 0.85)

train_initial = data.iloc[:train_end].copy()
validation_data = data.iloc[train_end:validation_end].copy()
test_data = data.iloc[validation_end:].copy()

training_cutoff = train_initial["received_at"].max()

available_mask = (
    train_initial["completed_at"] <= training_cutoff
)

train_data = train_initial.loc[available_mask].copy()

print("\nDATA SPLIT")
print("-" * 45)
print("Total:", total_rows)
print("Training initial:", len(train_initial))
print("Available training:", len(train_data))
print("Validation:", len(validation_data))
print("Final test (not evaluated):", len(test_data))
print("Training cutoff:", training_cutoff)

y_train = train_data["late"]
y_validation = validation_data["late"]


# ============================================================
# 8. TRAIN AND COMPARE
# ============================================================

results = []
predictions_output = []

for feature_name, features in FEATURE_SETS.items():

    numeric_features = [
        col for col in features if col != "service_name"
    ]

    preprocessor = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_features,
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="most_frequent"
                )),
                ("onehot", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                )),
            ]),
            CATEGORICAL,
        ),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])

    X_train = train_data[features].copy()
    X_validation = validation_data[features].copy()

    print("\n" + "=" * 65)
    print("TRAINING:", feature_name)
    print("=" * 65)

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_validation)[:, 1]

    predicted = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predicted,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "feature_set": feature_name,
        "training_rows": len(train_data),
        "validation_rows": len(validation_data),
        "threshold": THRESHOLD,
        "accuracy": accuracy_score(y_validation, predicted),
        "balanced_accuracy": balanced_accuracy_score(
            y_validation, predicted
        ),
        "precision": precision_score(
            y_validation, predicted, zero_division=0
        ),
        "recall": recall_score(
            y_validation, predicted, zero_division=0
        ),
        "f1": f1_score(
            y_validation, predicted, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_validation, probabilities
        ),
        "pr_auc": average_precision_score(
            y_validation, probabilities
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    results.append(metrics)

    print(pd.Series(metrics).to_string())

    model_path = MODEL_DIR / f"ablation_{feature_name}.joblib"
    joblib.dump(model, model_path)

    predictions_output.append(pd.DataFrame({
        "order_id": validation_data["id"].values,
        "received_at": validation_data["received_at"].values,
        "actual_late": y_validation.values,
        "predicted_probability": probabilities,
        "predicted_late": predicted,
        "feature_set": feature_name,
    }))


# ============================================================
# 9. SAVE COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    METRIC_DIR / "workload_ablation_metrics.csv",
    index=False,
)

all_predictions = pd.concat(
    predictions_output,
    ignore_index=True,
)

all_predictions.to_csv(
    REPORT_DIR / "workload_ablation_predictions.csv",
    index=False,
)

print("\n" + "=" * 65)
print("ABLATION COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nBaseline PR-AUC:", round(y_validation.mean(), 4))

print("\nSaved:")
print(METRIC_DIR / "workload_ablation_metrics.csv")
print(REPORT_DIR / "workload_ablation_predictions.csv")

print("\nFinal test was NOT evaluated.")