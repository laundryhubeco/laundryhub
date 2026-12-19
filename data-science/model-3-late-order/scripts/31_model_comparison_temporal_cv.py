from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score,
    balanced_accuracy_score,
)

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"
OUT_DIR = ROOT / "experiments" / "model_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FOLDS = 5
RANDOM_STATE = 42

print("=" * 65)
print("MODEL COMPARISON - TEMPORAL CROSS VALIDATION")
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
].copy()

data["late"] = (
    data["completed_at"] > data["estimated_completed_at"]
).astype(int)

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
    raise ValueError("Ada service_name kosong.")

received_wib = data["received_at"].dt.tz_convert("Asia/Jakarta")
data["received_hour"] = received_wib.dt.hour
data["received_dayofweek"] = received_wib.dt.day_of_week
data = data.sort_values("received_at").reset_index(drop=True)

# 2. Customer history
data["customer_previous_orders"] = 0
data["customer_previous_late_rate"] = 0.0

for customer_id, group in data.groupby("customer_id"):
    if pd.isna(customer_id):
        continue

    completed_ns = group["completed_at"].astype("int64").to_numpy()
    received_ns = group["received_at"].astype("int64").to_numpy()
    late_values = group["late"].to_numpy()

    idx = np.argsort(completed_ns)
    completed_ns = completed_ns[idx]
    late_values = late_values[idx]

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

BASE = [
    "received_hour", "received_dayofweek",
    "quantity", "unit_price", "total_amount",
]
HISTORY = BASE + [
    "customer_previous_orders", "customer_previous_late_rate",
]

FEATURE_SETS = {
    "baseline": BASE,
    "customer_history": HISTORY,
}

# 3. Models
def build_model(classifier, features):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric, features),
            ("categorical", categorical, ["service_name"]),
        ],
        sparse_threshold=0,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])

MODELS = {
    "random_forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "extra_trees": ExtraTreesClassifier(
        n_estimators=300, min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "gradient_boosting": GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.05,
        max_depth=2, random_state=RANDOM_STATE,
    ),
    "hist_gradient_boosting": HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05,
        max_leaf_nodes=15, l2_regularization=1.0,
        random_state=RANDOM_STATE,
    ),
    "svm_rbf": SVC(
        kernel="rbf", C=1.0,     ),
}

# 4. Temporal folds
development_rows = int(len(data) * 0.70)
development = data.iloc[:development_rows].copy()

validation_rows = development_rows // (N_FOLDS + 1)
initial_training_rows = development_rows - N_FOLDS * validation_rows

results = []

for fold in range(N_FOLDS):
    train_end = initial_training_rows + fold * validation_rows
    val_end = train_end + validation_rows

    train_initial = development.iloc[:train_end].copy()
    val = development.iloc[train_end:val_end].copy()

    cutoff = train_initial["received_at"].max()
    train = train_initial[train_initial["completed_at"] <= cutoff].copy()

    X_val_y = val["late"]

    if train["late"].nunique() < 2 or X_val_y.nunique() < 2:
        raise ValueError(f"Fold {fold + 1}: hanya satu kelas.")

    print(f"\nFOLD {fold + 1} | Train: {len(train)} | Val: {len(val)}")

    for feature_name, features in FEATURE_SETS.items():
        columns = features + ["service_name"]

        for model_name, classifier in MODELS.items():
            model = build_model(classifier, features)
            weights = compute_sample_weight("balanced", train["late"])

            model.fit(
                train[columns],
                train["late"],
                classifier__sample_weight=weights,
            )

            if hasattr(model, "predict_proba"):
                scores = model.predict_proba(val[columns])[:, 1]
            else:
                scores = model.decision_function(val[columns])

            predictions = model.predict(val[columns])

            metrics = {
                "fold": fold + 1,
                "feature_set": feature_name,
                "model": model_name,
                "pr_auc": average_precision_score(X_val_y, scores),
                "roc_auc": roc_auc_score(X_val_y, scores),
                "f1": f1_score(X_val_y, predictions, zero_division=0),
                "precision": precision_score(X_val_y, predictions, zero_division=0),
                "recall": recall_score(X_val_y, predictions, zero_division=0),
                "balanced_accuracy": balanced_accuracy_score(
                    X_val_y, predictions
                ),
            }

            results.append(metrics)

            print(
                f"{feature_name} | {model_name}: "
                f"PR-AUC={metrics['pr_auc']:.4f} "
                f"ROC-AUC={metrics['roc_auc']:.4f} "
                f"F1={metrics['f1']:.4f}"
            )

# 5. Save results
fold_df = pd.DataFrame(results)
fold_df.to_csv(OUT_DIR / "fold_metrics.csv", index=False)

summary = (
    fold_df.groupby(["feature_set", "model"])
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

summary.to_csv(OUT_DIR / "model_comparison_summary.csv", index=False)

print("\n" + "=" * 65)
print("MODEL COMPARISON SUMMARY")
print("=" * 65)
print(summary.round(4).to_string(index=False))
print("\nSaved to:", OUT_DIR)
print("Final test was NOT used.")


