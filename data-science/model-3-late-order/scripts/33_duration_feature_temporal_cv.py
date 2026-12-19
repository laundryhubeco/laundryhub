from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score,
    balanced_accuracy_score,
)

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"
OUT_DIR = ROOT / "experiments" / "duration_feature_temporal_cv"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FOLDS = 5
RANDOM_STATE = 42
C_VALUE = 100
THRESHOLD = 0.50

print("=" * 65)
print("MODEL 3 - MODEL 2 DURATION FEATURE TEMPORAL CV")
print("=" * 65)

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
    & orders["customer_id"].notna()
].copy()

data["late"] = (
    data["completed_at"] > data["estimated_completed_at"]
).astype(int)

data["actual_completion_hours"] = (
    data["completed_at"] - data["received_at"]
).dt.total_seconds() / 3600

data["estimated_duration_hours"] = (
    data["estimated_completed_at"] - data["received_at"]
).dt.total_seconds() / 3600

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

# 3. Model 2 v2 time features (Asia/Jakarta)
received_wib = data["received_at"].dt.tz_convert("Asia/Jakarta")
data["received_hour"] = received_wib.dt.hour
data["received_dayofweek"] = received_wib.dt.day_of_week
data["day_of_week"] = received_wib.dt.day_of_week
data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
data["received_hour_wib"] = received_wib.dt.hour
data["month"] = received_wib.dt.strftime("%Y-%m")

data = data.sort_values("received_at").reset_index(drop=True)

# 4. Customer history: hanya outcome yang selesai sebelum order diterima
data["customer_previous_orders"] = 0
data["customer_previous_late_rate"] = 0.0

for customer_id, group in data.groupby("customer_id"):
    completed_ns = group["completed_at"].astype("int64").to_numpy()
    received_ns = group["received_at"].astype("int64").to_numpy()
    late_values = group["late"].to_numpy()

    sort_idx = np.argsort(completed_ns)
    completed_ns = completed_ns[sort_idx]
    late_values = late_values[sort_idx]

    cumulative_late = np.concatenate([[0], np.cumsum(late_values)])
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

# 5. Generate monthly out-of-time Model 2 predictions
# Sama dengan Model 2 v2: service_name + day_of_week +
# is_weekend + received_hour_wib -> Linear Regression.
DURATION_FEATURES = [
    "service_name",
    "day_of_week",
    "is_weekend",
    "received_hour_wib",
]

def build_duration_model():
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

data["predicted_completion_hours"] = np.nan
duration_audit = []

for month in sorted(data["month"].unique()):
    month_start = (
        pd.Period(month, freq="M")
        .start_time
        .tz_localize("Asia/Jakarta")
        .tz_convert("UTC")
    )

    # Hanya label durasi yang sudah tersedia sebelum awal bulan.
    duration_train = data[
        (data["completed_at"] < month_start)
        & (data["received_at"] < month_start)
    ].copy()

    duration_predict = data[data["month"] == month].copy()

    if len(duration_train) < 30:
        duration_audit.append({
            "month": month,
            "n_train": len(duration_train),
            "n_predict": len(duration_predict),
            "status": "SKIPPED - insufficient training data",
        })
        continue

    duration_model = build_duration_model()
    duration_model.fit(
        duration_train[DURATION_FEATURES],
        duration_train["actual_completion_hours"],
    )

    predictions = duration_model.predict(
        duration_predict[DURATION_FEATURES]
    )

    data.loc[
        duration_predict.index, "predicted_completion_hours"
    ] = predictions

    duration_audit.append({
        "month": month,
        "training_cutoff_utc": str(month_start),
        "latest_training_completion_utc": str(
            duration_train["completed_at"].max()
        ),
        "n_train": len(duration_train),
        "n_predict": len(duration_predict),
        "status": "OK",
    })

    print(
        f"Duration {month}: train={len(duration_train)}, "
        f"predict={len(duration_predict)}"
    )

data["predicted_duration_eta_gap"] = (
    data["predicted_completion_hours"]
    - data["estimated_duration_hours"]
)

audit_df = pd.DataFrame(duration_audit)
audit_df.to_csv(OUT_DIR / "duration_oof_audit.csv", index=False)

# 6. Classifier features
BASE_NUMERIC = [
    "received_hour",
    "received_dayofweek",
    "quantity",
    "unit_price",
    "total_amount",
]

HISTORY_NUMERIC = BASE_NUMERIC + [
    "customer_previous_orders",
    "customer_previous_late_rate",
]

FEATURE_SETS = {
    "baseline": BASE_NUMERIC,
    "customer_history": HISTORY_NUMERIC,
    "history_plus_duration": HISTORY_NUMERIC + [
        "predicted_completion_hours"
    ],
    "history_plus_duration_gap": HISTORY_NUMERIC + [
        "predicted_completion_hours",
        "predicted_duration_eta_gap",
    ],
}

def build_classifier(numeric_features):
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

# Gunakan baris yang sama untuk semua feature set agar perbandingan adil.
usable_data = data[
    data["predicted_completion_hours"].notna()
].copy().reset_index(drop=True)

development_rows = int(len(usable_data) * 0.70)
development_data = usable_data.iloc[:development_rows].copy()

validation_rows = development_rows // (N_FOLDS + 1)
initial_training_rows = development_rows - N_FOLDS * validation_rows

fold_results = []
prediction_outputs = []

for fold in range(N_FOLDS):
    train_end = initial_training_rows + fold * validation_rows
    validation_end = train_end + validation_rows

    train_initial = development_data.iloc[:train_end].copy()
    validation_data = development_data.iloc[
        train_end:validation_end
    ].copy()

    # Semua label training harus sudah tersedia saat validasi dimulai.
    validation_start = validation_data["received_at"].min()

    train_data = train_initial[
        train_initial["completed_at"] < validation_start
    ].copy()

    y_train = train_data["late"]
    y_val = validation_data["late"]

    if y_train.nunique() < 2 or y_val.nunique() < 2:
        raise ValueError(f"Fold {fold + 1}: hanya satu kelas.")

    print(
        f"\nFOLD {fold + 1}: "
        f"train={len(train_data)}, validation={len(validation_data)}"
    )
    print("Validation start:", validation_start)
    print("Latest training completion:", train_data["completed_at"].max())

    for name, numeric_features in FEATURE_SETS.items():
        features = numeric_features + ["service_name"]

        model = build_classifier(numeric_features)
        model.fit(train_data[features], y_train)

        probabilities = model.predict_proba(
            validation_data[features]
        )[:, 1]

        predictions = (probabilities >= THRESHOLD).astype(int)

        metrics = {
            "fold": fold + 1,
            "feature_set": name,
            "n_train": len(train_data),
            "n_validation": len(validation_data),
            "pr_auc": average_precision_score(y_val, probabilities),
            "roc_auc": roc_auc_score(y_val, probabilities),
            "f1": f1_score(y_val, predictions, zero_division=0),
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y_val, predictions
            ),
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

# 7. Save results
fold_df = pd.DataFrame(fold_results)
fold_df.to_csv(OUT_DIR / "duration_feature_fold_metrics.csv", index=False)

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
    .sort_values("mean_pr_auc", ascending=False)
)

summary.to_csv(OUT_DIR / "duration_feature_summary.csv", index=False)

predictions = pd.concat(prediction_outputs, ignore_index=True)
predictions.to_csv(
    OUT_DIR / "duration_feature_predictions.csv", index=False
)

print("\n" + "=" * 65)
print("SUMMARY - SORTED BY MEAN PR-AUC")
print("=" * 65)
print(summary.round(4).to_string(index=False))

print("\nResults saved to:", OUT_DIR)
print("Final test was NOT used.")
