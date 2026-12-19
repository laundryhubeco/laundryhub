from pathlib import Path
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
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

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"

OUT_DIR = ROOT / "experiments" / "corrected_tuning"
MODEL_DIR = OUT_DIR / "models"
METRIC_DIR = OUT_DIR / "metrics"
REPORT_DIR = OUT_DIR / "reports"

for folder in [MODEL_DIR, METRIC_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. LOAD DATA
# ==================================================

orders = pd.read_csv(DATA_DIR / "orders_supabase.csv")
items = pd.read_csv(DATA_DIR / "order_items_supabase.csv")

for col in ["received_at", "estimated_completed_at", "completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col],
        format="mixed",
        errors="coerce",
        utc=True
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

FEATURES = [
    "received_hour",
    "received_dayofweek",
    "service_name",
    "quantity",
    "unit_price",
    "total_amount"
]

NUMERIC_FEATURES = [
    "received_hour",
    "received_dayofweek",
    "quantity",
    "unit_price",
    "total_amount"
]

CATEGORICAL_FEATURES = ["service_name"]

TARGET = "late"

df = df.sort_values("received_at").reset_index(drop=True)

# ==================================================
# 4. OUTER CHRONOLOGICAL SPLIT
# ==================================================

n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = df.iloc[:train_end].copy()
val_df = df.iloc[train_end:val_end].copy()

X_train_raw = train_raw[FEATURES].copy()
y_train_raw = train_raw[TARGET].copy()

X_val = val_df[FEATURES].copy()
y_val = val_df[TARGET].copy()

# Final training cutoff.
final_cutoff = train_raw["received_at"].max()

# Label harus sudah tersedia pada final training cutoff.
final_eligible = (
    train_raw["completed_at"] <= final_cutoff
)

X_train = X_train_raw.loc[final_eligible].copy()
y_train = y_train_raw.loc[final_eligible].copy()

print("\n===== OUTER SPLIT =====")
print("Total dataset:", n)
print("Training awal:", len(train_raw))
print("Training tersedia:", len(X_train))
print("Training dikeluarkan:", len(train_raw) - len(X_train))
print("Validation:", len(val_df))
print("Test: tidak digunakan")

print("\nFinal training cutoff:", final_cutoff)

assert len(X_train) == 3174
assert y_train.nunique() == 2
assert y_val.nunique() == 2

# ==================================================
# 5. CUSTOM TEMPORAL CROSS VALIDATION
# ==================================================

n_splits = 5
tscv = TimeSeriesSplit(n_splits=n_splits)

cv_splits = []
fold_audit = []

for fold_number, (train_idx, validation_idx) in enumerate(
    tscv.split(X_train_raw), start=1
):

    fold_train_raw = train_raw.iloc[train_idx]

    # Cutoff simulasi untuk fold ini.
    fold_cutoff = fold_train_raw["received_at"].max()

    # Filter label yang belum tersedia pada cutoff fold.
    available_mask = (
        fold_train_raw["completed_at"] <= fold_cutoff
    ).to_numpy()

    eligible_train_idx = train_idx[available_mask]

    fold_y_train = y_train_raw.iloc[eligible_train_idx]
    fold_y_val = y_train_raw.iloc[validation_idx]

    if fold_y_train.nunique() < 2:
        raise ValueError(
            f"Fold {fold_number}: training hanya memiliki satu kelas."
        )

    if fold_y_val.nunique() < 2:
        raise ValueError(
            f"Fold {fold_number}: validation hanya memiliki satu kelas."
        )

    assert (
        train_raw.iloc[eligible_train_idx]["completed_at"]
        <= fold_cutoff
    ).all()

    cv_splits.append((
        eligible_train_idx,
        validation_idx
    ))

    fold_audit.append({
        "fold": fold_number,
        "training_rows_initial": len(train_idx),
        "training_rows_available": len(eligible_train_idx),
        "training_rows_excluded": (
            len(train_idx) - len(eligible_train_idx)
        ),
        "validation_rows": len(validation_idx),
        "training_cutoff": fold_cutoff,
        "training_late_rate": fold_y_train.mean(),
        "validation_late_rate": fold_y_val.mean(),
        "training_class_0": int((fold_y_train == 0).sum()),
        "training_class_1": int((fold_y_train == 1).sum()),
        "validation_class_0": int((fold_y_val == 0).sum()),
        "validation_class_1": int((fold_y_val == 1).sum())
    })

print("\n===== CUSTOM TEMPORAL CV AUDIT =====")
fold_audit_df = pd.DataFrame(fold_audit)
print(fold_audit_df.to_string(index=False))

# Simpan audit fold.
fold_audit_df.to_csv(
    METRIC_DIR / "temporal_cv_fold_audit.csv",
    index=False
)

# ==================================================
# 6. PREPROCESSING
# ==================================================

def make_preprocessor(scale_numeric):
    if scale_numeric:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
    else:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

# ==================================================
# 7. MODEL PIPELINES
# ==================================================

logistic_pipeline = Pipeline([
    ("preprocessor", make_preprocessor(True)),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

rf_pipeline = Pipeline([
    ("preprocessor", make_preprocessor(False)),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

pipelines = {
    "logistic_regression": logistic_pipeline,
    "random_forest": rf_pipeline
}

param_grids = {
    "logistic_regression": {
        "classifier__C": [0.01, 0.1, 1, 10, 100]
    },
    "random_forest": {
        "classifier__max_depth": [3, 5, 8, None],
        "classifier__min_samples_leaf": [5, 10, 20],
        "classifier__max_features": ["sqrt", 0.8]
    }
}

# ==================================================
# 8. TUNING
# ==================================================

cv_results = []
validation_metrics = []
validation_predictions = []

for model_name, pipeline in pipelines.items():

    print(f"\n===== TUNING {model_name.upper()} =====")

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grids[model_name],
        scoring="average_precision",
        cv=cv_splits,
        refit=False,
        n_jobs=1,
        verbose=1,
        return_train_score=True,
        error_score="raise"
    )

    # CV hanya menggunakan training awal.
    # Setiap fold memiliki training index yang sudah difilter.
    search.fit(X_train_raw, y_train_raw)

    print("Best CV PR-AUC:", round(search.best_score_, 4))
    print("Best parameters:", search.best_params_)

    cv_df = pd.DataFrame(search.cv_results_)
    cv_df["model"] = model_name
    cv_results.append(cv_df)

    # Penting:
    # Refit manual hanya pada 3.174 label yang tersedia
    # pada final training cutoff.
    best_model = clone(pipeline)
    best_model.set_params(**search.best_params_)
    best_model.fit(X_train, y_train)

    joblib.dump(
        best_model,
        MODEL_DIR / f"tuned_{model_name}_corrected.joblib"
    )

    # ==================================================
    # 9. VALIDATION EVALUATION
    # ==================================================

    y_pred = best_model.predict(X_val)
    y_proba = best_model.predict_proba(X_val)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_pred,
        labels=[0, 1]
    ).ravel()

    validation_metrics.append({
        "model": model_name,
        "cv_best_pr_auc": search.best_score_,
        "validation_accuracy": accuracy_score(y_val, y_pred),
        "validation_precision": precision_score(
            y_val, y_pred, zero_division=0
        ),
        "validation_recall": recall_score(
            y_val, y_pred, zero_division=0
        ),
        "validation_f1": f1_score(
            y_val, y_pred, zero_division=0
        ),
        "validation_roc_auc": roc_auc_score(y_val, y_proba),
        "validation_pr_auc": average_precision_score(y_val, y_proba),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "best_parameters": str(search.best_params_),
        "refit_training_rows": len(X_train),
        "refit_training_cutoff": final_cutoff
    })

    validation_predictions.append(pd.DataFrame({
        "order_code": val_df["order_code"].to_numpy(),
        "received_at": val_df["received_at"].to_numpy(),
        "actual": y_val.to_numpy(),
        "predicted": y_pred,
        "probability_late": y_proba,
        "model": model_name
    }))

# ==================================================
# 10. SAVE RESULTS
# ==================================================

all_cv_results = pd.concat(cv_results, ignore_index=True)

all_cv_results.to_csv(
    METRIC_DIR / "corrected_tuning_cv_results.csv",
    index=False
)

metrics_df = pd.DataFrame(validation_metrics)

metrics_df.to_csv(
    METRIC_DIR / "corrected_tuned_validation_metrics.csv",
    index=False
)

predictions_df = pd.concat(
    validation_predictions,
    ignore_index=True
)

predictions_df.to_csv(
    REPORT_DIR / "corrected_tuned_validation_predictions.csv",
    index=False
)

# ==================================================
# 11. SUMMARY
# ==================================================

print("\n===== CORRECTED TUNING SUMMARY =====")
print(
    metrics_df[
        [
            "model",
            "cv_best_pr_auc",
            "validation_pr_auc",
            "validation_f1",
            "validation_recall"
        ]
    ].round(4).to_string(index=False)
)

print("\n===== OUTPUT FILES =====")
print("Output directory:", OUT_DIR)
print("Fold audit:", METRIC_DIR / "temporal_cv_fold_audit.csv")
print("CV results:", METRIC_DIR / "corrected_tuning_cv_results.csv")
print("Validation metrics:", METRIC_DIR / "corrected_tuned_validation_metrics.csv")
print("Validation predictions:", REPORT_DIR / "corrected_tuned_validation_predictions.csv")

print("\nCorrected temporal tuning selesai.")
print("Refit menggunakan training dengan label tersedia saja.")
print("Test set tidak digunakan.")
