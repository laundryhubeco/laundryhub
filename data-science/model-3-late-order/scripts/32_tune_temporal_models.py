from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DATA = REPO / "data-science" / "dataset"
OUT = ROOT / "experiments" / "hyperparameter_tuning"
OUT.mkdir(parents=True, exist_ok=True)

FOLDS = 5
SEED = 42

print("=" * 65)
print("TEMPORAL HYPERPARAMETER TUNING")
print("=" * 65)

# Load and prepare data
orders = pd.read_csv(DATA / "orders_supabase.csv")
items = pd.read_csv(DATA / "order_items_supabase.csv")

for col in ["received_at", "estimated_completed_at", "completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col], format="mixed", errors="coerce", utc=True
    )

d = orders[
    (orders.data_source == "historical")
    & orders.received_at.notna()
    & orders.estimated_completed_at.notna()
    & orders.completed_at.notna()
].copy()

d["late"] = (d.completed_at > d.estimated_completed_at).astype(int)

item_features = (
    items.groupby("order_id")
    .agg(
        quantity=("quantity", "sum"),
        unit_price=("unit_price", "mean"),
        service_name=("service_name_snapshot", "first"),
    )
    .reset_index()
)

d = d.merge(
    item_features, left_on="id", right_on="order_id",
    how="left", validate="one_to_one"
)

if d.service_name.isna().any():
    raise ValueError("service_name kosong.")

wib = d.received_at.dt.tz_convert("Asia/Jakarta")
d["received_hour"] = wib.dt.hour
d["received_dayofweek"] = wib.dt.day_of_week
d = d.sort_values("received_at").reset_index(drop=True)

# Customer history
d["customer_previous_orders"] = 0
d["customer_previous_late_rate"] = 0.0

for customer_id, group in d.groupby("customer_id"):
    if pd.isna(customer_id):
        continue

    completed = group.completed_at.astype("int64").to_numpy()
    received = group.received_at.astype("int64").to_numpy()
    late = group.late.to_numpy()

    idx = np.argsort(completed)
    completed, late = completed[idx], late[idx]

    cumulative = np.concatenate([[0], np.cumsum(late)])
    count = np.searchsorted(completed, received, side="left")
    previous_late = cumulative[count]

    rate = np.divide(
        previous_late, count,
        out=np.zeros(len(group), dtype=float),
        where=count > 0,
    )

    d.loc[group.index, "customer_previous_orders"] = count
    d.loc[group.index, "customer_previous_late_rate"] = rate

BASE = [
    "received_hour", "received_dayofweek",
    "quantity", "unit_price", "total_amount",
]
HISTORY = BASE + [
    "customer_previous_orders", "customer_previous_late_rate",
]

# Candidate configurations
CANDIDATES = {
    "svm_rbf": {
        "features": HISTORY,
        "params": [
            {"C": c, "gamma": g}
            for c in [0.1, 1, 10, 100]
            for g in ["scale", 0.1]
        ],
    },
    "extra_trees": {
        "features": HISTORY,
        "params": [
            {"n_estimators": 300, "max_depth": depth,
             "min_samples_leaf": leaf, "max_features": "sqrt"}
            for depth, leaf in [(None, 3), (None, 5), (10, 3),
                                (10, 5), (20, 5), (None, 10)]
        ],
    },
    "hist_gradient_boosting": {
        "features": BASE,
        "params": [
            {"max_iter": iterations, "learning_rate": rate,
             "max_leaf_nodes": leaves, "l2_regularization": 1.0}
            for iterations, rate, leaves in [
                (100, 0.03, 7), (150, 0.05, 7),
                (150, 0.05, 15), (200, 0.05, 15),
                (150, 0.1, 15), (200, 0.05, 31),
            ]
        ],
    },
}

def build_pipeline(model_name, params, features):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    prep = ColumnTransformer([
        ("numeric", numeric, features),
        ("categorical", categorical, ["service_name"]),
    ], sparse_threshold=0)

    if model_name == "svm_rbf":
        classifier = SVC(kernel="rbf", **params)
    elif model_name == "extra_trees":
        classifier = ExtraTreesClassifier(
            random_state=SEED, n_jobs=-1, **params
        )
    else:
        classifier = HistGradientBoostingClassifier(
            random_state=SEED, **params
        )

    return Pipeline([
        ("preprocessor", prep),
        ("classifier", classifier),
    ])

# Outer temporal CV
development = d.iloc[:int(len(d) * 0.70)].copy()
val_size = len(development) // (FOLDS + 1)
initial_size = len(development) - FOLDS * val_size

outer_results = []
selected_params = []

for fold in range(FOLDS):
    train_end = initial_size + fold * val_size
    val_end = train_end + val_size

    train_initial = development.iloc[:train_end].copy()
    outer_val = development.iloc[train_end:val_end].copy()

    cutoff = train_initial.received_at.max()
    outer_train = train_initial[
        train_initial.completed_at <= cutoff
    ].copy()

    if len(outer_train) < 100:
        raise ValueError("Data training terlalu sedikit.")

    # Inner chronological split for parameter selection
    split = int(len(outer_train) * 0.80)
    inner_initial = outer_train.iloc[:split].copy()
    inner_val = outer_train.iloc[split:].copy()

    inner_cutoff = inner_initial.received_at.max()
    inner_train = inner_initial[
        inner_initial.completed_at <= inner_cutoff
    ].copy()

    if inner_train.late.nunique() < 2 or inner_val.late.nunique() < 2:
        raise ValueError(f"Fold {fold + 1}: inner split hanya satu kelas.")

    print(f"\nOUTER FOLD {fold + 1}")
    print("Inner train:", len(inner_train),
          "| Inner validation:", len(inner_val),
          "| Outer train:", len(outer_train),
          "| Outer validation:", len(outer_val))

    for model_name, config in CANDIDATES.items():
        features = config["features"]
        cols = features + ["service_name"]
        tuning_scores = []

        # Select parameters using inner validation only
        for params in config["params"]:
            model = build_pipeline(model_name, params, features)
            weights = compute_sample_weight("balanced", inner_train.late)

            model.fit(
                inner_train[cols], inner_train.late,
                classifier__sample_weight=weights,
            )

            if hasattr(model, "predict_proba"):
                scores = model.predict_proba(inner_val[cols])[:, 1]
            else:
                scores = model.decision_function(inner_val[cols])

            score = average_precision_score(inner_val.late, scores)
            tuning_scores.append((score, params))

        best_score, best_params = max(tuning_scores, key=lambda x: x[0])

        # Refit selected model on all outer training data
        final_model = build_pipeline(model_name, best_params, features)
        weights = compute_sample_weight("balanced", outer_train.late)

        final_model.fit(
            outer_train[cols], outer_train.late,
            classifier__sample_weight=weights,
        )

        if hasattr(final_model, "predict_proba"):
            outer_scores = final_model.predict_proba(outer_val[cols])[:, 1]
        else:
            outer_scores = final_model.decision_function(outer_val[cols])

        predictions = final_model.predict(outer_val[cols])

        metrics = {
            "fold": fold + 1,
            "model": model_name,
            "inner_best_pr_auc": best_score,
            "outer_pr_auc": average_precision_score(
                outer_val.late, outer_scores
            ),
            "outer_roc_auc": roc_auc_score(
                outer_val.late, outer_scores
            ),
            "outer_f1": f1_score(
                outer_val.late, predictions, zero_division=0
            ),
            "best_params": str(best_params),
        }
        outer_results.append(metrics)
        selected_params.append({
            "fold": fold + 1,
            "model": model_name,
            "best_params": str(best_params),
            "inner_pr_auc": best_score,
        })

        print(
            f"{model_name}: inner PR-AUC={best_score:.4f} | "
            f"outer PR-AUC={metrics['outer_pr_auc']:.4f} | "
            f"outer ROC-AUC={metrics['outer_roc_auc']:.4f}"
        )

# Save results
result_df = pd.DataFrame(outer_results)
result_df.to_csv(OUT / "tuning_fold_results.csv", index=False)
pd.DataFrame(selected_params).to_csv(
    OUT / "selected_parameters.csv", index=False
)

summary = (
    result_df.groupby("model")
    .agg(
        mean_pr_auc=("outer_pr_auc", "mean"),
        std_pr_auc=("outer_pr_auc", "std"),
        mean_roc_auc=("outer_roc_auc", "mean"),
        mean_f1=("outer_f1", "mean"),
    )
    .reset_index()
    .sort_values("mean_pr_auc", ascending=False)
)

summary.to_csv(OUT / "tuning_summary.csv", index=False)

print("\n" + "=" * 65)
print("NESTED TEMPORAL CV SUMMARY")
print("=" * 65)
print(summary.round(4).to_string(index=False))
print("\nResults saved to:", OUT)
print("Final test was NOT used.")
