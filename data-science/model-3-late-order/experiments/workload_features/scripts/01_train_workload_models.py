
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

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

MODEL_DIR = EXPERIMENT_DIR / "models"
METRIC_DIR = EXPERIMENT_DIR / "metrics"
REPORT_DIR = EXPERIMENT_DIR / "reports"

for folder in [MODEL_DIR, METRIC_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
THRESHOLD = 0.50


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 65)
print("MODEL 3 - LATE ORDER PREDICTION")
print("EXPERIMENT: WORKLOAD FEATURES")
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

# Semua order historis yang memiliki waktu penerimaan.
# Order yang belum selesai tetap dapat menjadi riwayat beban order.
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

print("\nHistorical orders with item information:", len(data))


# ============================================================
# 4. WORKLOAD FEATURE ENGINEERING
# ============================================================

# Semua fitur workload hanya menggunakan order yang masuk
# SEBELUM waktu penerimaan order yang sedang diprediksi.

data = data.sort_values("received_at").reset_index(drop=True)

timestamps = data["received_at"].astype("int64").to_numpy()
quantities = data["quantity"].to_numpy(dtype=float)

# Prefix sum untuk menghitung total kuantitas sebelumnya.
quantity_prefix = np.concatenate([
    [0.0],
    np.cumsum(quantities),
])


def calculate_global_workload(window_hours):
    """
    Menghitung jumlah order dan total kuantitas
    dalam jendela waktu sebelum order diterima.

    Order dengan timestamp yang sama tidak saling
    menghitung sebagai order sebelumnya.
    """

    window_ns = int(window_hours * 60 * 60 * 1_000_000_000)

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


# Beban order global.
data["orders_received_last_6h"], _ = (
    calculate_global_workload(6)
)

(
    data["orders_received_last_24h"],
    data["quantity_received_last_24h"],
) = calculate_global_workload(24)


# Beban order untuk layanan yang sama.
same_service_counts = np.zeros(len(data), dtype=int)

for service_name, group in data.groupby("service_name", sort=False):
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
# 5. TARGET AND BASE FEATURES
# ============================================================

# Target hanya dibuat untuk order dengan label lengkap.
data = data.dropna(
    subset=[
        "completed_at",
        "estimated_completed_at",
    ]
).copy()

data["late"] = (
    data["completed_at"] > data["estimated_completed_at"]
).astype(int)

# Konversi waktu ke WIB.
received_wib = data["received_at"].dt.tz_convert("Asia/Jakarta")

data["received_hour"] = received_wib.dt.hour
data["received_dayofweek"] = received_wib.dt.day_of_week


# ============================================================
# 6. DEFINE FEATURES
# ============================================================

NUMERIC_FEATURES = [
    "received_hour",
    "received_dayofweek",
    "quantity",
    "unit_price",
    "total_amount",
    "orders_received_last_6h",
    "orders_received_last_24h",
    "quantity_received_last_24h",
    "same_service_orders_last_24h",
]

CATEGORICAL_FEATURES = [
    "service_name",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

X = data[FEATURES].copy()
y = data["late"].copy()


# ============================================================
# 7. CHRONOLOGICAL SPLIT
# ============================================================

data = data.sort_values("received_at").reset_index(drop=True)

X = data[FEATURES].copy()
y = data["late"].copy()

total_rows = len(data)

train_end = int(total_rows * 0.70)
validation_end = int(total_rows * 0.85)

X_train_initial = X.iloc[:train_end].copy()
y_train_initial = y.iloc[:train_end].copy()

X_validation = X.iloc[train_end:validation_end].copy()
y_validation = y.iloc[train_end:validation_end].copy()

X_test = X.iloc[validation_end:].copy()
y_test = y.iloc[validation_end:].copy()

train_initial = data.iloc[:train_end].copy()
validation_data = data.iloc[train_end:validation_end].copy()
test_data = data.iloc[validation_end:].copy()

# Training hanya menggunakan label yang sudah tersedia
# pada cutoff waktu training.
training_cutoff = train_initial["received_at"].max()

available_mask = (
    train_initial["completed_at"] <= training_cutoff
)

X_train = X_train_initial.loc[available_mask].copy()
y_train = y_train_initial.loc[available_mask].copy()

print("\nCHRONOLOGICAL DATA SPLIT")
print("-" * 45)
print("Total eligible labeled data:", total_rows)
print("Initial training:", len(X_train_initial))
print("Available training labels:", len(X_train))
print("Excluded training labels:", len(X_train_initial) - len(X_train))
print("Validation:", len(X_validation))
print("Final test (not evaluated):", len(X_test))
print("Training cutoff:", training_cutoff)

print("\nValidation late rate:", round(y_validation.mean(), 4))
print("Validation class distribution:")
print(y_validation.value_counts().to_string())


# ============================================================
# 8. PREPROCESSING
# ============================================================

numeric_scaled = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

numeric_unscaled = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])

categorical = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )),
])

preprocessor_lr = ColumnTransformer([
    ("numeric", numeric_scaled, NUMERIC_FEATURES),
    ("categorical", categorical, CATEGORICAL_FEATURES),
])

preprocessor_tree = ColumnTransformer([
    ("numeric", numeric_unscaled, NUMERIC_FEATURES),
    ("categorical", categorical, CATEGORICAL_FEATURES),
])


# ============================================================
# 9. DEFINE MODELS
# ============================================================

models = {
    "logistic_regression": Pipeline([
        ("preprocessor", preprocessor_lr),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ]),

    "random_forest": Pipeline([
        ("preprocessor", preprocessor_tree),
        ("classifier", RandomForestClassifier(
            n_estimators=500,
            max_depth=12,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ]),

    "hist_gradient_boosting": Pipeline([
        ("preprocessor", preprocessor_tree),
        ("classifier", HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )),
    ]),
}


# ============================================================
# 10. TRAIN AND VALIDATE
# ============================================================

results = []
prediction_outputs = []

for model_name, model in models.items():

    print("\n" + "=" * 65)
    print("TRAINING:", model_name)
    print("=" * 65)

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_validation)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "model": model_name,
        "training_rows": len(X_train),
        "validation_rows": len(X_validation),
        "validation_late_rate": y_validation.mean(),
        "threshold": THRESHOLD,
        "accuracy": accuracy_score(y_validation, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_validation,
            predictions,
        ),
        "precision": precision_score(
            y_validation,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_validation,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y_validation,
            predictions,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_validation,
            probabilities,
        ),
        "pr_auc": average_precision_score(
            y_validation,
            probabilities,
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    results.append(metrics)

    print(pd.Series(metrics).to_string())

    # Simpan masing-masing model.
    model_path = MODEL_DIR / f"{model_name}.joblib"
    joblib.dump(model, model_path)

    prediction_outputs.append(pd.DataFrame({
        "order_id": validation_data["id"].values,
        "received_at": validation_data["received_at"].values,
        "actual_late": y_validation.values,
        "predicted_probability": probabilities,
        "predicted_late": predictions,
        "model": model_name,
    }))


# ============================================================
# 11. COMPARE VALIDATION RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["pr_auc", "roc_auc", "f1"],
    ascending=False,
).reset_index(drop=True)

print("\n" + "=" * 65)
print("VALIDATION MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

# Baseline PR-AUC = proporsi kelas positif.
baseline_pr_auc = y_validation.mean()

print("\nBaseline PR-AUC:", round(baseline_pr_auc, 4))


# ============================================================
# 12. SAVE RESULTS
# ============================================================

metrics_path = METRIC_DIR / "workload_validation_metrics.csv"

results_df.to_csv(metrics_path, index=False)

all_predictions = pd.concat(
    prediction_outputs,
    ignore_index=True,
)

prediction_path = (
    REPORT_DIR / "workload_validation_predictions.csv"
)

all_predictions.to_csv(prediction_path, index=False)


# ============================================================
# 13. SAVE BEST VALIDATION MODEL
# ============================================================

best_model_name = results_df.iloc[0]["model"]

best_model_path = MODEL_DIR / "best_workload_model.joblib"

joblib.dump(models[best_model_name], best_model_path)

summary = pd.DataFrame([{
    "best_model": best_model_name,
    "selection_metric": "validation_pr_auc",
    "best_validation_pr_auc": results_df.iloc[0]["pr_auc"],
    "baseline_pr_auc": baseline_pr_auc,
    "training_rows": len(X_train),
    "validation_rows": len(X_validation),
    "final_test_rows_not_evaluated": len(X_test),
    "training_cutoff": str(training_cutoff),
}])

summary_path = METRIC_DIR / "workload_experiment_summary.csv"
summary.to_csv(summary_path, index=False)


print("\n" + "=" * 65)
print("EXPERIMENT COMPLETED")
print("=" * 65)

print("Best model:", best_model_name)
print("Validation PR-AUC:", round(results_df.iloc[0]["pr_auc"], 4))
print("Baseline PR-AUC:", round(baseline_pr_auc, 4))

print("\nSaved files:")
print(metrics_path)
print(prediction_path)
print(summary_path)
print(best_model_path)

print("\nFinal test was NOT evaluated or used for model selection.")
