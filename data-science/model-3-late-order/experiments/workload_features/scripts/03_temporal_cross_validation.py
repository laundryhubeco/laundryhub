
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
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
)


# ============================================================
# 1. PATH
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
N_FOLDS = 5


# ============================================================
# 2. LOAD AND PREPARE DATA
# ============================================================

print("=" * 70)
print("MODEL 3 - TEMPORAL CROSS VALIDATION")
print("=" * 70)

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

print("Historical orders with items:", len(data))


# ============================================================
# 3. WORKLOAD FEATURES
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
# 4. TARGET AND TIME FEATURES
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

data = data.sort_values("received_at").reset_index(drop=True)

print("Eligible labeled orders:", len(data))


# ============================================================
# 5. FEATURE SETS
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
# 6. TEMPORAL FOLD CONFIGURATION
# ============================================================

# CV hanya menggunakan 70% periode paling awal.
# 15% validation dan 15% final test tidak disentuh.

development_rows = int(len(data) * 0.70)
development_data = data.iloc[:development_rows].copy()

validation_rows = development_rows // (N_FOLDS + 1)
initial_training_rows = (
    development_rows - N_FOLDS * validation_rows
)

print("\nTEMPORAL CV CONFIGURATION")
print("-" * 50)
print("Development rows:", development_rows)
print("Initial training rows:", initial_training_rows)
print("Validation rows per fold:", validation_rows)
print("Number of folds:", N_FOLDS)


# ============================================================
# 7. MODEL BUILDER
# ============================================================

def build_model(features):

    numeric_features = [
        col for col in features
        if col != "service_name"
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

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])


# ============================================================
# 8. RUN TEMPORAL CROSS VALIDATION
# ============================================================

fold_results = []
prediction_outputs = []

for fold in range(N_FOLDS):

    train_end = initial_training_rows + fold * validation_rows
    validation_end = train_end + validation_rows

    train_initial = development_data.iloc[:train_end].copy()
    validation_data = development_data.iloc[
        train_end:validation_end
    ].copy()

    training_cutoff = train_initial["received_at"].max()

    available_mask = (
        train_initial["completed_at"] <= training_cutoff
    )

    train_data = train_initial.loc[available_mask].copy()

    y_train = train_data["late"]
    y_validation = validation_data["late"]

    print("\n" + "=" * 70)
    print(f"FOLD {fold + 1}")
    print("=" * 70)

    print("Initial training:", len(train_initial))
    print("Available training:", len(train_data))
    print("Excluded labels:", len(train_initial) - len(train_data))
    print("Validation:", len(validation_data))
    print("Training cutoff:", training_cutoff)

    if y_train.nunique() < 2 or y_validation.nunique() < 2:
        raise ValueError(
            f"Fold {fold + 1} hanya memiliki satu kelas. "
            "Periksa distribusi target dan pembagian temporal."
        )

    for feature_name, features in FEATURE_SETS.items():

        model = build_model(features)

        model.fit(
            train_data[features],
            y_train,
        )

        probabilities = model.predict_proba(
            validation_data[features]
        )[:, 1]

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

        metrics = {
            "fold": fold + 1,
            "feature_set": feature_name,
            "training_rows": len(train_data),
            "validation_rows": len(validation_data),
            "validation_late_rate": y_validation.mean(),
            "threshold": THRESHOLD,
            "pr_auc": average_precision_score(
                y_validation, probabilities
            ),
            "roc_auc": roc_auc_score(
                y_validation, probabilities
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y_validation, predictions
            ),
            "precision": precision_score(
                y_validation, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_validation, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_validation, predictions, zero_division=0
            ),
        }

        fold_results.append(metrics)

        print(
            f"{feature_name}: "
            f"PR-AUC={metrics['pr_auc']:.4f}, "
            f"ROC-AUC={metrics['roc_auc']:.4f}"
        )

        prediction_outputs.append(pd.DataFrame({
            "fold": fold + 1,
            "feature_set": feature_name,
            "order_id": validation_data["id"].values,
            "received_at": validation_data["received_at"].values,
            "actual_late": y_validation.values,
            "predicted_probability": probabilities,
            "predicted_late": predictions,
        }))


# ============================================================
# 9. SAVE FOLD RESULTS
# ============================================================

fold_df = pd.DataFrame(fold_results)

fold_path = METRIC_DIR / "temporal_cv_fold_metrics.csv"
fold_df.to_csv(fold_path, index=False)

predictions_df = pd.concat(
    prediction_outputs,
    ignore_index=True,
)

predictions_path = (
    REPORT_DIR / "temporal_cv_predictions.csv"
)

predictions_df.to_csv(predictions_path, index=False)


# ============================================================
# 10. SUMMARY
# ============================================================

summary_df = (
    fold_df.groupby("feature_set")
    .agg(
        folds=("fold", "count"),
        mean_pr_auc=("pr_auc", "mean"),
        std_pr_auc=("pr_auc", "std"),
        mean_roc_auc=("roc_auc", "mean"),
        std_roc_auc=("roc_auc", "std"),
        mean_f1=("f1", "mean"),
        mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean"),
        mean_balanced_accuracy=("balanced_accuracy", "mean"),
    )
    .reset_index()
)

summary_path = METRIC_DIR / "temporal_cv_summary.csv"
summary_df.to_csv(summary_path, index=False)

print("\n" + "=" * 70)
print("TEMPORAL CV FOLD RESULTS")
print("=" * 70)
print(fold_df.to_string(index=False))

print("\n" + "=" * 70)
print("TEMPORAL CV SUMMARY")
print("=" * 70)
print(summary_df.to_string(index=False))

base_mean = summary_df.loc[
    summary_df["feature_set"] == "base_features",
    "mean_pr_auc",
].iloc[0]

workload_mean = summary_df.loc[
    summary_df["feature_set"] == "workload_features",
    "mean_pr_auc",
].iloc[0]

print("\nWorkload PR-AUC improvement:", round(
    workload_mean - base_mean, 4
))

print("\nSaved files:")
print(fold_path)
print(summary_path)
print(predictions_path)

print("\nFINAL TEST WAS NOT USED.")
