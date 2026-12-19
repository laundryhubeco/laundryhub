from pathlib import Path
import pandas as pd
import joblib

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

ROOT = Path("data-science/model-3-late-order")
DATA = Path("data-science/dataset")

MODEL_DIR = ROOT / "models"
METRIC_DIR = ROOT / "results/metrics"
REPORT_DIR = ROOT / "results/reports"

for folder in [MODEL_DIR, METRIC_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. LOAD DATA
# ==================================================

orders = pd.read_csv(DATA / "orders_supabase.csv")
items = pd.read_csv(DATA / "order_items_supabase.csv")

for col in ["received_at", "estimated_completed_at", "completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col],
        format="mixed",
        errors="coerce",
        utc=True
    )

df = orders[
    (orders["data_source"] == "historical")
    & orders["completed_at"].notna()
    & orders["estimated_completed_at"].notna()
].copy()

# Label sementara, konsisten dengan baseline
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

TARGET = "late"

df = df.sort_values("received_at").reset_index(drop=True)

X = df[FEATURES].copy()
y = df[TARGET].copy()

# ==================================================
# 4. CHRONOLOGICAL SPLIT
# ==================================================

n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:val_end]
y_val = y.iloc[train_end:val_end]

print("===== DATASET TUNING =====")
print("Total:", len(df))
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Test: tidak digunakan")

# ==================================================
# 5. PREPROCESSING
# ==================================================

NUMERIC_FEATURES = [
    "received_hour",
    "received_dayofweek",
    "quantity",
    "unit_price",
    "total_amount"
]

CATEGORICAL_FEATURES = ["service_name"]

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
# 6. PIPELINES DAN PARAMETER TUNING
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

pipelines = {
    "logistic_regression": logistic_pipeline,
    "random_forest": rf_pipeline
}

# ==================================================
# 7. TIME SERIES CROSS VALIDATION
# ==================================================

tscv = TimeSeriesSplit(n_splits=5)

cv_results = []
best_models = {}
validation_metrics = []
validation_predictions = []

for model_name, pipeline in pipelines.items():

    print(f"\n===== TUNING {model_name.upper()} =====")

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grids[model_name],
        scoring="average_precision",
        cv=tscv,
        refit=True,
        n_jobs=1,
        verbose=1,
        return_train_score=True
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    best_models[model_name] = best_model

    print("Best CV PR-AUC:", round(search.best_score_, 4))
    print("Best parameters:", search.best_params_)

    # Simpan seluruh hasil CV
    cv_df = pd.DataFrame(search.cv_results_)
    cv_df["model"] = model_name
    cv_results.append(cv_df)

    # Simpan model tuning tanpa menimpa baseline
    joblib.dump(
        best_model,
        MODEL_DIR / f"tuned_{model_name}.joblib"
    )

    # ==================================================
    # 8. VALIDATION EVALUATION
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
        "best_parameters": str(search.best_params_)
    })

    validation_predictions.append(pd.DataFrame({
        "row_index": X_val.index,
        "model": model_name,
        "actual": y_val.to_numpy(),
        "predicted": y_pred,
        "probability_late": y_proba
    }))

# ==================================================
# 9. SAVE RESULTS
# ==================================================

all_cv_results = pd.concat(cv_results, ignore_index=True)

all_cv_results.to_csv(
    METRIC_DIR / "tuning_cv_results.csv",
    index=False
)

metrics_df = pd.DataFrame(validation_metrics)

metrics_df.to_csv(
    METRIC_DIR / "tuned_validation_metrics.csv",
    index=False
)

predictions_df = pd.concat(
    validation_predictions,
    ignore_index=True
)

predictions_df.to_csv(
    REPORT_DIR / "tuned_validation_predictions.csv",
    index=False
)

# ==================================================
# 10. SUMMARY
# ==================================================

print("\n===== HASIL TUNING DAN VALIDATION =====")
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

print("\n===== FILE TERSIMPAN =====")
print(METRIC_DIR / "tuning_cv_results.csv")
print(METRIC_DIR / "tuned_validation_metrics.csv")
print(REPORT_DIR / "tuned_validation_predictions.csv")

print("\n===== MODEL TUNING =====")
print(MODEL_DIR / "tuned_logistic_regression.joblib")
print(MODEL_DIR / "tuned_random_forest.joblib")

print("\nTuning selesai.")
print("Test set tetap tidak digunakan.")
