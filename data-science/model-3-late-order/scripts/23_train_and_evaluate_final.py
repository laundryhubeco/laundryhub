
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =========================================================
# 1. PATH DAN KONFIGURASI
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"

BASE_DIR = ROOT / "experiments" / "duration_regression"
EXP20_DIR = BASE_DIR / "feature_experiments_20"
FINAL_DIR = BASE_DIR / "final_test_22"

AUDIT_DIR = FINAL_DIR / "audit"
MODEL_DIR = FINAL_DIR / "models"
METRIC_DIR = FINAL_DIR / "metrics"
REPORT_DIR = FINAL_DIR / "reports"

CONFIG_PATH = EXP20_DIR / "best_cv_config.json"

for folder in [MODEL_DIR, METRIC_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "final_duration_ridge.joblib"
CONFIG_OUT = MODEL_DIR / "final_model_config.json"
PREDICTION_PATH = REPORT_DIR / "final_test_predictions.csv"
METRIC_PATH = METRIC_DIR / "final_test_metrics.csv"

# Pengaman evaluasi satu kali
protected_outputs = [
    MODEL_PATH,
    CONFIG_OUT,
    PREDICTION_PATH,
    METRIC_PATH,
]

existing = [str(path) for path in protected_outputs if path.exists()]

if existing:
    raise FileExistsError(
        "Artefak final sudah ada. Script dihentikan agar "
        "hasil evaluasi test tidak tertimpa:\n"
        + "\n".join(existing)
    )

EXCLUDED_CODES = ["ORD04601", "ORD04602"]
ALPHA = 1.0

NUMERIC_FEATURES = [
    "received_hour_sin",
    "received_hour_cos",
    "received_dow_sin",
    "received_dow_cos",
    "log_quantity",
    "log_unit_price",
    "log_total_amount",
]

CATEGORICAL_FEATURES = ["service_name"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# =========================================================
# 2. VERIFIKASI KONFIGURASI TERPILIH
# =========================================================

with open(CONFIG_PATH, encoding="utf-8") as f:
    selected_config = json.load(f)

assert selected_config["experiment"] == "cyclic_log_combined"
assert float(selected_config["alpha"]) == ALPHA
assert selected_config["test_used"] is False
assert selected_config["numeric_features"] == NUMERIC_FEATURES

print("===== MODEL CONFIGURATION =====")
print("Model: Ridge Regression")
print("Experiment:", selected_config["experiment"])
print("Alpha:", ALPHA)
print("Test used before this script: False")


# =========================================================
# 3. LOAD DATA DAN TARGET
# =========================================================

orders = pd.read_csv(DATA_DIR / "orders_supabase.csv")
items = pd.read_csv(DATA_DIR / "order_items_supabase.csv")

for col in ["received_at", "completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col],
        format="mixed",
        errors="coerce",
        utc=True,
    )

for col in ["quantity", "unit_price"]:
    items[col] = pd.to_numeric(
        items[col],
        errors="coerce",
    )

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
# 4. RECREATE FINAL TEMPORAL SPLIT
# =========================================================

n = len(historical)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

original_train = historical.iloc[:train_end].copy()
original_val = historical.iloc[train_end:val_end].copy()
original_test = historical.iloc[val_end:].copy()

test_cutoff = original_val["received_at"].max()

historical_model = historical[
    ~historical["order_code"].isin(EXCLUDED_CODES)
].copy()

train_initial = historical_model[
    historical_model["received_at"] <= test_cutoff
].copy()

train = train_initial[
    train_initial["completed_at"] <= test_cutoff
].copy()

unavailable = train_initial[
    train_initial["completed_at"] > test_cutoff
].copy()

test = historical_model[
    historical_model["received_at"] > test_cutoff
].copy()

assert n == 4570
assert len(original_train) == 3199
assert len(original_val) == 685
assert len(original_test) == 686
assert len(train_initial) == 3884
assert len(train) == 3853
assert len(unavailable) == 31
assert len(test) == 684

assert (train["completed_at"] <= test_cutoff).all()
assert (test["received_at"] > test_cutoff).all()

print("\n===== FINAL DATASET =====")
print("Training initial:", len(train_initial))
print("Training eligible:", len(train))
print("Labels unavailable:", len(unavailable))
print("Final test:", len(test))
print("Training cutoff:", test_cutoff)
print(
    "Training cutoff WIB:",
    test_cutoff.tz_convert("Asia/Jakarta"),
)


# =========================================================
# 5. AGREGASI FITUR ORDER ITEM
# =========================================================

item_features = (
    items.groupby("order_id")
    .agg(
        quantity=("quantity", "sum"),
        unit_price=("unit_price", "mean"),
        item_lines=("id", "count"),
        service_name=(
            "service_name_snapshot",
            lambda x: " | ".join(
                sorted(x.dropna().astype(str).unique())
            ),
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
        validate="one_to_one",
    )

    if df["item_lines"].isna().any():
        raise ValueError("Ada pesanan tanpa item.")

    if (df["item_lines"] != 1).any():
        raise ValueError(
            "Ditemukan pesanan multi-item. "
            "Model belum divalidasi untuk kondisi ini."
        )

    received_wib = df["received_at"].dt.tz_convert(
        "Asia/Jakarta"
    )

    df["received_hour"] = received_wib.dt.hour
    df["received_dayofweek"] = received_wib.dt.day_of_week

    df["received_hour_sin"] = np.sin(
        2 * np.pi * df["received_hour"] / 24
    )
    df["received_hour_cos"] = np.cos(
        2 * np.pi * df["received_hour"] / 24
    )

    df["received_dow_sin"] = np.sin(
        2 * np.pi * df["received_dayofweek"] / 7
    )
    df["received_dow_cos"] = np.cos(
        2 * np.pi * df["received_dayofweek"] / 7
    )

    for col in ["quantity", "unit_price", "total_amount"]:
        if df[col].isna().any():
            raise ValueError(f"{col} memiliki nilai kosong.")

        if (df[col] < 0).any():
            raise ValueError(f"{col} memiliki nilai negatif.")

        df[f"log_{col}"] = np.log1p(df[col])

    if df[FEATURES].isna().any().any():
        raise ValueError("Fitur model memiliki nilai kosong.")

    return df


train_df = build_features(train)
test_df = build_features(test)

assert len(train_df) == 3853
assert len(test_df) == 684


# =========================================================
# 6. BANGUN PIPELINE FINAL
# =========================================================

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

final_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge(alpha=ALPHA)),
])


# =========================================================
# 7. TRAIN FINAL MODEL
# =========================================================

print("\n===== FINAL TRAINING =====")

final_model.fit(
    train_df[FEATURES],
    train_df["duration_hours"],
)

print("Training selesai.")
print("Training rows:", len(train_df))


# =========================================================
# 8. FINAL TEST - EVALUASI SATU KALI
# =========================================================

print("\n===== FINAL TEST EVALUATION =====")

predictions = final_model.predict(
    test_df[FEATURES]
)

actual = test_df["duration_hours"].to_numpy()

mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(mean_squared_error(actual, predictions))
r2 = r2_score(actual, predictions)

error = predictions - actual
absolute_error = np.abs(error)

metrics = {
    "model": "Ridge Regression",
    "experiment": "cyclic_log_combined",
    "alpha": ALPHA,
    "training_rows": len(train_df),
    "test_rows": len(test_df),
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2,
    "mean_error": float(np.mean(error)),
    "median_error": float(np.median(error)),
    "P90_absolute_error": float(np.quantile(absolute_error, 0.90)),
    "P95_absolute_error": float(np.quantile(absolute_error, 0.95)),
    "max_absolute_error": float(np.max(absolute_error)),
    "underprediction_count": int((error < 0).sum()),
    "overprediction_count": int((error > 0).sum()),
    "test_used": True,
}

metrics_df = pd.DataFrame([metrics])

print(metrics_df.round(4).to_string(index=False))


# =========================================================
# 9. PREDICTION REPORT
# =========================================================

prediction_df = pd.DataFrame({
    "order_code": test_df["order_code"].values,
    "received_at": test_df["received_at"].values,
    "service_name": test_df["service_name"].values,
    "actual_duration_hours": actual,
    "predicted_duration_hours": predictions,
    "error_hours": error,
    "absolute_error_hours": absolute_error,
})

prediction_df.to_csv(
    PREDICTION_PATH,
    index=False,
)


# =========================================================
# 10. ERROR PER LAYANAN
# =========================================================

service_records = []

for service, group in prediction_df.groupby("service_name"):

    service_records.append({
        "service_name": service,
        "n": len(group),
        "MAE": mean_absolute_error(
            group["actual_duration_hours"],
            group["predicted_duration_hours"],
        ),
        "RMSE": np.sqrt(mean_squared_error(
            group["actual_duration_hours"],
            group["predicted_duration_hours"],
        )),
        "mean_error": group["error_hours"].mean(),
    })

service_df = pd.DataFrame(service_records)

service_df.to_csv(
    METRIC_DIR / "final_test_by_service.csv",
    index=False,
)


# =========================================================
# 11. AUDIT PESANAN DURASI PANJANG
# =========================================================

long_df = prediction_df[
    prediction_df["actual_duration_hours"] >= 60
].copy()

if len(long_df) > 0:
    long_metrics = {
        "n": len(long_df),
        "MAE": mean_absolute_error(
            long_df["actual_duration_hours"],
            long_df["predicted_duration_hours"],
        ),
        "RMSE": np.sqrt(mean_squared_error(
            long_df["actual_duration_hours"],
            long_df["predicted_duration_hours"],
        )),
        "mean_error": long_df["error_hours"].mean(),
        "underprediction_count": int(
            (long_df["error_hours"] < 0).sum()
        ),
        "overprediction_count": int(
            (long_df["error_hours"] > 0).sum()
        ),
    }
else:
    long_metrics = {"n": 0}

pd.DataFrame([long_metrics]).to_csv(
    METRIC_DIR / "final_test_long_duration.csv",
    index=False,
)


# =========================================================
# 12. SIMPAN METRIK DAN MODEL
# =========================================================

metrics_df.to_csv(
    METRIC_PATH,
    index=False,
)

joblib.dump(
    final_model,
    MODEL_PATH,
)

final_config = {
    "model": "Ridge Regression",
    "experiment": "cyclic_log_combined",
    "alpha": ALPHA,
    "numeric_features": NUMERIC_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "training_rows_initial": len(train_initial),
    "training_rows_eligible": len(train_df),
    "unavailable_training_labels": len(unavailable),
    "test_rows": len(test_df),
    "training_cutoff_utc": str(test_cutoff),
    "training_cutoff_wib": str(
        test_cutoff.tz_convert("Asia/Jakarta")
    ),
    "excluded_order_codes": EXCLUDED_CODES,
    "test_used": True,
    "test_evaluation_count": 1,
}

with open(CONFIG_OUT, "w", encoding="utf-8") as f:
    json.dump(final_config, f, indent=4, ensure_ascii=False)


# =========================================================
# 13. RINGKASAN
# =========================================================

print("\n===== SERVICE METRICS =====")
print(service_df.round(4).to_string(index=False))

print("\n===== LONG DURATION METRICS =====")
print(pd.DataFrame([long_metrics]).round(4).to_string(index=False))

print("\n===== OUTPUT =====")
print("Model:", MODEL_PATH)
print("Config:", CONFIG_OUT)
print("Predictions:", PREDICTION_PATH)
print("Metrics:", METRIC_PATH)
print("Service metrics:", METRIC_DIR / "final_test_by_service.csv")
print("Long duration:", METRIC_DIR / "final_test_long_duration.csv")

print("\nFinal test selesai.")
print("Test dievaluasi satu kali.")
print("Dataset sumber tidak diubah.")
