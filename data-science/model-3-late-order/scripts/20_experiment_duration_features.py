
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# =========================================================
# 1. PATH DAN KONFIGURASI
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"

OUT_DIR = ROOT / "experiments" / "duration_regression" / "feature_experiments_20"
METRIC_DIR = OUT_DIR / "metrics"
REPORT_DIR = OUT_DIR / "reports"
MODEL_DIR = OUT_DIR / "models"

for folder in [METRIC_DIR, REPORT_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

EXCLUDED_CODES = ["ORD04601", "ORD04602"]
ALPHAS = [0.1, 1.0, 10.0, 50.0, 100.0]
RANDOM_STATE = 42

# =========================================================
# 2. LOAD DATA DAN PEMBENTUKAN TARGET
# =========================================================

orders = pd.read_csv(DATA_DIR / "orders_supabase.csv")
items = pd.read_csv(DATA_DIR / "order_items_supabase.csv")

for col in ["received_at", "completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col],
        format="mixed",
        errors="coerce",
        utc=True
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

historical = historical.sort_values(
    "received_at"
).reset_index(drop=True)

# =========================================================
# 3. RECREATE TEMPORAL SPLIT
# =========================================================

n = len(historical)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

original_train = historical.iloc[:train_end].copy()
original_val = historical.iloc[train_end:val_end].copy()

train_cutoff = original_train["received_at"].max()
val_cutoff = original_val["received_at"].max()

historical = historical[
    ~historical["order_code"].isin(EXCLUDED_CODES)
].copy()

# Seluruh training awal, termasuk label yang belum tersedia
train_initial = historical[
    historical["received_at"] <= train_cutoff
].copy()

# Label training final hanya yang sudah tersedia pada cutoff
train_eligible = train_initial[
    train_initial["completed_at"] <= train_cutoff
].copy()

val = historical[
    (historical["received_at"] > train_cutoff)
    & (historical["received_at"] <= val_cutoff)
].copy()

print("===== TEMPORAL DATASET =====")
print("Original historical:", n)
print("Training initial:", len(train_initial))
print("Training eligible:", len(train_eligible))
print("Validation:", len(val))
print("Training cutoff:", train_cutoff)
print("Validation cutoff:", val_cutoff)

assert n == 4570, "Jumlah data historis berubah."
assert len(train_initial) == 3199
assert len(train_eligible) == 3174
assert len(val) == 685

# =========================================================
# 4. AGREGASI FITUR ORDER ITEM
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

    # Representasi siklik jam (24 jam)
    df["received_hour_sin"] = np.sin(
        2 * np.pi * df["received_hour"] / 24
    )
    df["received_hour_cos"] = np.cos(
        2 * np.pi * df["received_hour"] / 24
    )

    # Representasi siklik hari (7 hari)
    df["received_dow_sin"] = np.sin(
        2 * np.pi * df["received_dayofweek"] / 7
    )
    df["received_dow_cos"] = np.cos(
        2 * np.pi * df["received_dayofweek"] / 7
    )

    # Transformasi log untuk fitur transaksi
    log_source = ["quantity", "unit_price", "total_amount"]

    for col in log_source:
        if df[col].isna().any():
            raise ValueError(f"Fitur {col} memiliki nilai kosong.")

        if (df[col] < 0).any():
            raise ValueError(f"Fitur {col} memiliki nilai negatif.")

        df[f"log_{col}"] = np.log1p(df[col])

    required = [
        "quantity",
        "unit_price",
        "total_amount",
        "service_name",
        "received_hour",
        "received_dayofweek",
    ]

    if df[required].isna().any().any():
        raise ValueError("Ada fitur dasar yang kosong.")

    return df

train_cv = build_features(train_initial)
train_final = build_features(train_eligible)
val_df = build_features(val)

# =========================================================
# 5. DEFINISI EKSPERIMEN
# =========================================================

EXPERIMENTS = {
    "baseline": {
        "numeric": [
            "received_hour",
            "received_dayofweek",
            "quantity",
            "unit_price",
            "total_amount",
        ]
    },

    "cyclic_time": {
        "numeric": [
            "received_hour_sin",
            "received_hour_cos",
            "received_dow_sin",
            "received_dow_cos",
            "quantity",
            "unit_price",
            "total_amount",
        ]
    },

    "log_features": {
        "numeric": [
            "received_hour",
            "received_dayofweek",
            "log_quantity",
            "log_unit_price",
            "log_total_amount",
        ]
    },

    "cyclic_log_combined": {
        "numeric": [
            "received_hour_sin",
            "received_hour_cos",
            "received_dow_sin",
            "received_dow_cos",
            "log_quantity",
            "log_unit_price",
            "log_total_amount",
        ]
    },
}

CATEGORICAL_FEATURES = ["service_name"]

# =========================================================
# 6. PIPELINE DAN METRIK
# =========================================================

def make_pipeline(numeric_features, alpha):
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", Ridge(alpha=alpha)),
    ])


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


# =========================================================
# 7. TEMPORAL CROSS-VALIDATION
#    Split memakai seluruh 3.199 baris training awal.
#    Label training disaring pada setiap fold.
# =========================================================

print("\n===== TEMPORAL CROSS VALIDATION =====")

tscv = TimeSeriesSplit(n_splits=5)
cv_records = []

for experiment_name, config in EXPERIMENTS.items():

    numeric_features = config["numeric"]
    feature_columns = numeric_features + CATEGORICAL_FEATURES

    for alpha in ALPHAS:

        for fold, (tr_idx, va_idx) in enumerate(
            tscv.split(train_cv),
            start=1
        ):

            fold_train = train_cv.iloc[tr_idx].copy()
            fold_val = train_cv.iloc[va_idx].copy()

            fold_cutoff = fold_train["received_at"].max()

            # Hanya label yang sudah tersedia pada cutoff fold
            fold_train_eligible = fold_train[
                fold_train["completed_at"] <= fold_cutoff
            ].copy()

            if len(fold_train_eligible) == 0:
                raise ValueError("Training fold kosong.")

            model = make_pipeline(numeric_features, alpha)

            model.fit(
                fold_train_eligible[feature_columns],
                fold_train_eligible["duration_hours"]
            )

            predictions = model.predict(
                fold_val[feature_columns]
            )

            metrics = calculate_metrics(
                fold_val["duration_hours"],
                predictions
            )

            cv_records.append({
                "experiment": experiment_name,
                "alpha": alpha,
                "fold": fold,
                "train_rows_initial": len(fold_train),
                "train_rows_eligible": len(fold_train_eligible),
                "train_labels_unavailable": (
                    len(fold_train) - len(fold_train_eligible)
                ),
                "validation_rows": len(fold_val),
                "train_cutoff": fold_cutoff,
                **metrics,
            })

            print(
                f"{experiment_name} | alpha={alpha} | "
                f"fold={fold} | "
                f"train={len(fold_train_eligible)} | "
                f"val={len(fold_val)} | "
                f"MAE={metrics['MAE']:.3f}"
            )

cv_df = pd.DataFrame(cv_records)

cv_df.to_csv(
    METRIC_DIR / "duration_feature_cv.csv",
    index=False
)

cv_summary = (
    cv_df.groupby(["experiment", "alpha"])
    .agg(
        mean_MAE=("MAE", "mean"),
        std_MAE=("MAE", "std"),
        mean_RMSE=("RMSE", "mean"),
        mean_R2=("R2", "mean"),
    )
    .reset_index()
    .sort_values(["mean_MAE", "std_MAE"])
)

cv_summary.to_csv(
    METRIC_DIR / "duration_feature_cv_summary.csv",
    index=False
)

print("\n===== CV RANKING =====")
print(cv_summary.round(4).to_string(index=False))

# =========================================================
# 8. VALIDATION
#    Hanya untuk pemeriksaan lanjutan kandidat CV.
# =========================================================

print("\n===== VALIDATION RESULTS =====")

validation_records = []

for experiment_name, config in EXPERIMENTS.items():

    numeric_features = config["numeric"]
    feature_columns = numeric_features + CATEGORICAL_FEATURES

    for alpha in ALPHAS:

        model = make_pipeline(numeric_features, alpha)

        model.fit(
            train_final[feature_columns],
            train_final["duration_hours"]
        )

        predictions = model.predict(
            val_df[feature_columns]
        )

        metrics = calculate_metrics(
            val_df["duration_hours"],
            predictions
        )

        validation_records.append({
            "experiment": experiment_name,
            "alpha": alpha,
            **metrics,
        })

validation_df = pd.DataFrame(validation_records)

validation_df.to_csv(
    METRIC_DIR / "duration_feature_validation.csv",
    index=False
)

print(
    validation_df.sort_values("MAE")
    .round(4)
    .to_string(index=False)
)

# =========================================================
# 9. SIMPAN KANDIDAT TERBAIK BERDASARKAN CV SAJA
# =========================================================

best = cv_summary.iloc[0]

best_experiment = best["experiment"]
best_alpha = float(best["alpha"])

best_numeric = EXPERIMENTS[best_experiment]["numeric"]
best_features = best_numeric + CATEGORICAL_FEATURES

best_model = make_pipeline(best_numeric, best_alpha)

best_model.fit(
    train_final[best_features],
    train_final["duration_hours"]
)

joblib.dump(
    best_model,
    MODEL_DIR / "best_cv_ridge.joblib"
)

best_config = {
    "selected_by": "mean temporal cross-validation MAE",
    "experiment": best_experiment,
    "alpha": best_alpha,
    "numeric_features": best_numeric,
    "categorical_features": CATEGORICAL_FEATURES,
    "training_rows_initial": len(train_initial),
    "training_rows_eligible": len(train_eligible),
    "validation_rows": len(val),
    "training_cutoff": str(train_cutoff),
    "cv_folds": 5,
    "alphas_tested": ALPHAS,
    "test_used": False,
}

with open(
    OUT_DIR / "best_cv_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(best_config, f, indent=4, ensure_ascii=False)

print("\n===== BEST CV CANDIDATE =====")
print("Experiment:", best_experiment)
print("Alpha:", best_alpha)
print("Mean CV MAE:", round(float(best["mean_MAE"]), 4))
print("CV MAE std:", round(float(best["std_MAE"]), 4))
print("\nHasil tersimpan di:", OUT_DIR)
print("Test tidak digunakan.")
print("Dataset sumber tidak diubah.")
