from pathlib import Path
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
# 1. PATH DAN KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"

OUT_DIR = ROOT / "experiments" / "service_feature_temporal_cv"
METRIC_DIR = OUT_DIR / "metrics"
REPORT_DIR = OUT_DIR / "reports"

for folder in [METRIC_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
C_VALUE = 100
THRESHOLD = 0.50
N_FOLDS = 5

# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("SERVICE FEATURE - TEMPORAL CROSS VALIDATION")
print("=" * 70)

orders = pd.read_csv(DATA_DIR / "orders_supabase.csv")
items = pd.read_csv(DATA_DIR / "order_items_supabase.csv")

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

data = orders[
    (orders["data_source"] == "historical")
    & orders["received_at"].notna()
    & orders["completed_at"].notna()
    & orders["estimated_completed_at"].notna()
].copy()

data["late"] = (
    data["completed_at"] > data["estimated_completed_at"]
).astype(int)

# ============================================================
# 3. FEATURE ENGINEERING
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

data = data.merge(
    item_features,
    left_on="id",
    right_on="order_id",
    how="left",
    validate="one_to_one",
)

if data["service_name"].isna().any():
    raise ValueError("Ada order yang tidak memiliki service_name.")

received_wib = data["received_at"].dt.tz_convert("Asia/Jakarta")

data["received_hour"] = received_wib.dt.hour
data["received_dayofweek"] = received_wib.dt.day_of_week

data = data.sort_values("received_at").reset_index(drop=True)

BASE_NUMERIC = [
    "received_hour",
    "received_dayofweek",
    "quantity",
    "unit_price",
    "total_amount",
]

FEATURE_SETS = {
    "baseline_no_service": BASE_NUMERIC,
    "baseline_with_service": BASE_NUMERIC + ["service_name"],
}

print("\nDATA SUMMARY")
print("Eligible labeled orders:", len(data))
print("Late rate:", round(data["late"].mean(), 4))
print("Service categories:", data["service_name"].nunique())

# ============================================================
# 4. TEMPORAL FOLD CONFIGURATION
# ============================================================

# Hanya 70% data paling awal yang digunakan untuk CV.
# 15% validation dan 15% final test tidak digunakan.

development_rows = int(len(data) * 0.70)
development_data = data.iloc[:development_rows].copy()

validation_rows = development_rows // (N_FOLDS + 1)
initial_training_rows = (
    development_rows - N_FOLDS * validation_rows
)

print("\nTEMPORAL CV CONFIGURATION")
print("Development rows:", development_rows)
print("Initial training rows:", initial_training_rows)
print("Validation rows per fold:", validation_rows)
print("Number of folds:", N_FOLDS)
print("Remaining rows outside CV:", len(data) - development_rows)

# ============================================================
# 5. MODEL BUILDER
# ============================================================

def build_model(include_service):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    transformers = [
        ("numeric", numeric_pipeline, BASE_NUMERIC),
    ]

    if include_service:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            ["service_name"],
        ))

    preprocessor = ColumnTransformer(transformers)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=C_VALUE,
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])

# ============================================================
# 6. RUN TEMPORAL CROSS VALIDATION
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

    train_data = train_initial[
        train_initial["completed_at"] <= training_cutoff
    ].copy()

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

    assert (train_data["completed_at"] <= training_cutoff).all()

    if y_train.nunique() < 2 or y_validation.nunique() < 2:
        raise ValueError(
            f"Fold {fold + 1} hanya memiliki satu kelas."
        )

    for feature_name, features in FEATURE_SETS.items():

        include_service = "service_name" in features
        model = build_model(include_service)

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
            f"ROC-AUC={metrics['roc_auc']:.4f}, "
            f"F1={metrics['f1']:.4f}"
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
# 7. SAVE RESULTS
# ============================================================

fold_df = pd.DataFrame(fold_results)

fold_path = METRIC_DIR / "service_temporal_cv_fold_metrics.csv"
fold_df.to_csv(fold_path, index=False)

predictions_df = pd.concat(
    prediction_outputs,
    ignore_index=True,
)

predictions_path = REPORT_DIR / "service_temporal_cv_predictions.csv"
predictions_df.to_csv(predictions_path, index=False)

# ============================================================
# 8. SUMMARY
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

summary_path = METRIC_DIR / "service_temporal_cv_summary.csv"
summary_df.to_csv(summary_path, index=False)

# ============================================================
# 9. PAIRED FOLD COMPARISON
# ============================================================

pivot = fold_df.pivot(
    index="fold",
    columns="feature_set",
    values="pr_auc",
)

pivot["service_pr_auc_difference"] = (
    pivot["baseline_with_service"]
    - pivot["baseline_no_service"]
)

print("\n" + "=" * 70)
print("TEMPORAL CV FOLD RESULTS")
print("=" * 70)
print(fold_df.round(4).to_string(index=False))

print("\n" + "=" * 70)
print("TEMPORAL CV SUMMARY")
print("=" * 70)
print(summary_df.round(4).to_string(index=False))

print("\nPAIRED PR-AUC DIFFERENCE PER FOLD")
print(pivot.round(4).to_string())

improved_folds = (
    pivot["service_pr_auc_difference"] > 0
).sum()

print("\nSERVICE FEATURE IMPROVEMENT")
print("Folds improved:", improved_folds, "/", N_FOLDS)
print(
    "Mean PR-AUC difference:",
    round(pivot["service_pr_auc_difference"].mean(), 4),
)

print("\nSAVED FILES")
print(fold_path)
print(summary_path)
print(predictions_path)

print("\nFINAL TEST WAS NOT USED.")
