
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# =========================================================
# 1. PATH
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"

OUT_DIR = ROOT / "experiments" / "duration_regression"
MODEL_DIR = OUT_DIR / "models"
METRIC_DIR = OUT_DIR / "metrics"
REPORT_DIR = OUT_DIR / "reports"

for folder in [MODEL_DIR, METRIC_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

EXCLUDED_CODES = ["ORD04601", "ORD04602"]

RANDOM_STATE = 42

# =========================================================
# 2. LOAD DATA
# =========================================================

orders = pd.read_csv(DATA_DIR / "orders_supabase.csv")
items = pd.read_csv(DATA_DIR / "order_items_supabase.csv")

for col in ["received_at", "completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col], format="mixed", errors="coerce", utc=True
    )

items["quantity"] = pd.to_numeric(items["quantity"], errors="coerce")
items["unit_price"] = pd.to_numeric(items["unit_price"], errors="coerce")

historical = orders[
    (orders["data_source"] == "historical")
    & orders["received_at"].notna()
    & orders["completed_at"].notna()
].copy()

historical["duration_hours"] = (
    historical["completed_at"] - historical["received_at"]
).dt.total_seconds() / 3600

historical = historical[
    historical["duration_hours"] > 0
].copy()

# =========================================================
# 3. RECREATE ORIGINAL TEMPORAL SPLIT
# =========================================================

historical = historical.sort_values(
    "received_at"
).reset_index(drop=True)

n = len(historical)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

original_train = historical.iloc[:train_end].copy()
original_val = historical.iloc[train_end:val_end].copy()
original_test = historical.iloc[val_end:].copy()

train_cutoff = original_train["received_at"].max()

# =========================================================
# 4. EXCLUDE UNRELIABLE TARGETS
# =========================================================

historical = historical[
    ~historical["order_code"].isin(EXCLUDED_CODES)
].copy()

train = historical[
    historical["received_at"] <= train_cutoff
].copy()

val = historical[
    (historical["received_at"] > train_cutoff)
    & (historical["received_at"] <= original_val["received_at"].max())
].copy()

test_diagnostic = historical[
    historical["received_at"] > original_val["received_at"].max()
].copy()

# Hanya label yang tersedia pada cutoff training
train_eligible = train[
    train["completed_at"] <= train_cutoff
].copy()

print("===== TEMPORAL DATASET =====")
print("Original historical:", n)
print("Excluded:", len(EXCLUDED_CODES))
print("Training initial:", len(train))
print("Training eligible:", len(train_eligible))
print("Validation:", len(val))
print("Test diagnostic:", len(test_diagnostic))
print("Training cutoff:", train_cutoff)

assert n == 4570, "Jumlah data historis berubah. Periksa sumber."
assert len(train) == 3199
assert len(train_eligible) == 3174
assert len(val) == 685
assert len(test_diagnostic) == 684

# =========================================================
# 5. FEATURE ENGINEERING
# =========================================================

item_features = (
    items.groupby("order_id")
    .agg(
        quantity=("quantity", "sum"),
        unit_price=("unit_price", "mean"),
        service_name=(
            "service_name_snapshot",
            lambda x: " | ".join(
                sorted(x.dropna().astype(str).unique())
            )
        ),
    )
    .reset_index()
)

def build_features(data):
    df = data.merge(
        item_features,
        left_on="id",
        right_on="order_id",
        how="left",
        validate="one_to_one"
    )

    received_wib = df["received_at"].dt.tz_convert("Asia/Jakarta")

    df["received_hour"] = received_wib.dt.hour
    df["received_dayofweek"] = received_wib.dt.day_of_week

    features = [
        "received_hour",
        "received_dayofweek",
        "quantity",
        "unit_price",
        "total_amount",
        "service_name",
    ]

    if df[features].isna().any().any():
        raise ValueError("Ada fitur kosong. Audit fitur sebelum training.")

    return df, features

train_df, FEATURES = build_features(train_eligible)
val_df, _ = build_features(val)

NUMERIC_FEATURES = [
    "received_hour",
    "received_dayofweek",
    "quantity",
    "unit_price",
    "total_amount",
]

CATEGORICAL_FEATURES = ["service_name"]

X_train = train_df[FEATURES]
y_train = train_df["duration_hours"]

X_val = val_df[FEATURES]
y_val = val_df["duration_hours"]

# =========================================================
# 6. PIPELINE
# =========================================================

def make_pipeline(model):
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_transformer, NUMERIC_FEATURES),
        ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

MODELS = {
    "dummy_median": DummyRegressor(strategy="median"),

    "ridge": Ridge(alpha=10.0),

    "random_forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=5,
        max_features=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}

# =========================================================
# 7. METRICS
# =========================================================

def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }

# =========================================================
# 8. TEMPORAL CROSS VALIDATION
# =========================================================

print("\n===== TEMPORAL CROSS VALIDATION =====")

tscv = TimeSeriesSplit(n_splits=5)

cv_records = []

for model_name, estimator in MODELS.items():

    fold_number = 0

    for tr_idx, va_idx in tscv.split(train_df):

        fold_number += 1

        fold_train = train_df.iloc[tr_idx].copy()
        fold_val = train_df.iloc[va_idx].copy()

        fold_cutoff = fold_train["received_at"].max()

        # Simulasi ketersediaan label pada waktu training
        fold_train = fold_train[
            fold_train["completed_at"] <= fold_cutoff
        ].copy()

        if len(fold_train) == 0:
            raise ValueError("Training fold kosong.")

        model = make_pipeline(estimator)

        model.fit(
            fold_train[FEATURES],
            fold_train["duration_hours"]
        )

        predictions = model.predict(fold_val[FEATURES])

        metrics = calculate_metrics(
            fold_val["duration_hours"],
            predictions
        )

        cv_records.append({
            "model": model_name,
            "fold": fold_number,
            "train_rows": len(fold_train),
            "validation_rows": len(fold_val),
            "train_cutoff": fold_cutoff,
            **metrics,
        })

        print(
            f"{model_name} | Fold {fold_number} | "
            f"MAE={metrics['MAE']:.3f} | "
            f"RMSE={metrics['RMSE']:.3f} | "
            f"R2={metrics['R2']:.3f}"
        )

cv_df = pd.DataFrame(cv_records)

cv_df.to_csv(
    METRIC_DIR / "duration_temporal_cv.csv",
    index=False
)

cv_summary = (
    cv_df.groupby("model")
    .agg(
        mean_MAE=("MAE", "mean"),
        std_MAE=("MAE", "std"),
        mean_RMSE=("RMSE", "mean"),
        mean_R2=("R2", "mean"),
    )
    .reset_index()
    .sort_values("mean_MAE")
)

cv_summary.to_csv(
    METRIC_DIR / "duration_temporal_cv_summary.csv",
    index=False
)

print("\n===== CV SUMMARY =====")
print(cv_summary.round(4).to_string(index=False))

# =========================================================
# 9. FINAL TRAINING AND VALIDATION
# =========================================================

print("\n===== VALIDATION RESULTS =====")

validation_records = []

for model_name, estimator in MODELS.items():

    model = make_pipeline(estimator)

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    metrics = calculate_metrics(y_val, predictions)

    validation_records.append({
        "model": model_name,
        **metrics,
    })

    prediction_df = pd.DataFrame({
        "order_code": val_df["order_code"].values,
        "received_at": val_df["received_at"].values,
        "service_name": val_df["service_name"].values,
        "actual_duration_hours": y_val.values,
        "predicted_duration_hours": predictions,
        "absolute_error_hours": np.abs(y_val.values - predictions),
    })

    prediction_df.to_csv(
        REPORT_DIR / f"{model_name}_validation_predictions.csv",
        index=False
    )

    joblib.dump(
        model,
        MODEL_DIR / f"{model_name}.joblib"
    )

    print(
        f"{model_name} | "
        f"MAE={metrics['MAE']:.3f} | "
        f"RMSE={metrics['RMSE']:.3f} | "
        f"R2={metrics['R2']:.3f}"
    )

validation_df = pd.DataFrame(validation_records).sort_values("MAE")

validation_df.to_csv(
    METRIC_DIR / "duration_validation_metrics.csv",
    index=False
)

# =========================================================
# 10. SAVE CONFIGURATION
# =========================================================

config = {
    "target": "duration_hours",
    "target_definition": "completed_at - received_at",
    "excluded_order_codes": EXCLUDED_CODES,
    "features": FEATURES,
    "numeric_features": NUMERIC_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "training_cutoff": str(train_cutoff),
    "training_initial_rows": len(train),
    "training_eligible_rows": len(train_eligible),
    "validation_rows": len(val),
    "test_diagnostic_rows": len(test_diagnostic),
    "test_used_for_model_selection": False,
    "random_state": RANDOM_STATE,
}

with open(
    OUT_DIR / "baseline_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(config, f, indent=4, ensure_ascii=False)

print("\n===== VALIDATION SUMMARY =====")
print(validation_df.round(4).to_string(index=False))

print("\n===== SELESAI =====")
print("Model:", MODEL_DIR)
print("Metrics:", METRIC_DIR)
print("Reports:", REPORT_DIR)
print("Test tidak digunakan untuk pemilihan model.")
print("Dataset sumber tidak diubah.")
