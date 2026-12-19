# membandingkan baseline dan kandidat fitur baru pada data validasi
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

METRIC_DIR = EXP20_DIR / "metrics"
REPORT_DIR = EXP20_DIR / "reports"
MODEL_DIR = EXP20_DIR / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = EXP20_DIR / "best_cv_config.json"
BEST_MODEL_PATH = MODEL_DIR / "best_cv_ridge.joblib"

EXCLUDED_CODES = ["ORD04601", "ORD04602"]
ALPHA = 1.0

CANDIDATES = {
    "baseline": [
        "received_hour",
        "received_dayofweek",
        "quantity",
        "unit_price",
        "total_amount",
    ],
    "cyclic_log_combined": [
        "received_hour_sin",
        "received_hour_cos",
        "received_dow_sin",
        "received_dow_cos",
        "log_quantity",
        "log_unit_price",
        "log_total_amount",
    ],
}

CATEGORICAL = ["service_name"]


# =========================================================
# 2. VALIDASI ARTEFAK
# =========================================================

if not CONFIG_PATH.exists():
    raise FileNotFoundError(CONFIG_PATH)

if not BEST_MODEL_PATH.exists():
    raise FileNotFoundError(BEST_MODEL_PATH)

with open(CONFIG_PATH, encoding="utf-8") as f:
    config = json.load(f)

assert config["experiment"] == "cyclic_log_combined"
assert float(config["alpha"]) == ALPHA
assert config["test_used"] is False

print("===== CONFIGURATION =====")
print("Selected model:", config["experiment"])
print("Alpha:", config["alpha"])
print("Test used:", config["test_used"])


# =========================================================
# 3. LOAD DATA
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
    items[col] = pd.to_numeric(items[col], errors="coerce")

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

# Temporal split dibuat sebelum mengecualikan dua anomali.
n = len(historical)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

original_train = historical.iloc[:train_end]
original_val = historical.iloc[train_end:val_end]

train_cutoff = original_train["received_at"].max()
val_cutoff = original_val["received_at"].max()

historical = historical[
    ~historical["order_code"].isin(EXCLUDED_CODES)
].copy()

train_initial = historical[
    historical["received_at"] <= train_cutoff
].copy()

train = train_initial[
    train_initial["completed_at"] <= train_cutoff
].copy()

val = historical[
    (historical["received_at"] > train_cutoff)
    & (historical["received_at"] <= val_cutoff)
].copy()

assert n == 4570
assert len(train_initial) == 3199
assert len(train) == 3174
assert len(val) == 685

print("\n===== DATA CHECK =====")
print("Training initial:", len(train_initial))
print("Training eligible:", len(train))
print("Validation:", len(val))
print("Training cutoff:", train_cutoff)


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

    required = [
        "quantity",
        "unit_price",
        "total_amount",
        "service_name",
    ]

    if df[required].isna().any().any():
        raise ValueError("Fitur dasar memiliki nilai kosong.")

    return df


train_df = build_features(train)
val_df = build_features(val)

assert len(val_df) == 685


# =========================================================
# 5. DEFINISI PIPELINE
# =========================================================

def make_pipeline(numeric_features):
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
        ("categorical", categorical_transformer, CATEGORICAL),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", Ridge(alpha=ALPHA)),
    ])


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


# =========================================================
# 6. TRAIN DAN PREDIKSI KEDUA KANDIDAT
# =========================================================

print("\n===== VALIDATION COMPARISON =====")

prediction_frames = []
overall_records = []

for name, numeric_features in CANDIDATES.items():

    features = numeric_features + CATEGORICAL

    model = make_pipeline(numeric_features)

    model.fit(
        train_df[features],
        train_df["duration_hours"],
    )

    predictions = model.predict(val_df[features])

    metrics = calculate_metrics(
        val_df["duration_hours"],
        predictions,
    )

    overall_records.append({
        "model": name,
        "alpha": ALPHA,
        **metrics,
    })

    prediction_frames.append(pd.DataFrame({
        "order_code": val_df["order_code"].values,
        "received_at": val_df["received_at"].values,
        "service_name": val_df["service_name"].values,
        "actual_duration_hours": val_df["duration_hours"].values,
        f"predicted_{name}_hours": predictions,
    }))

    print(
        f"{name}: "
        f"MAE={metrics['MAE']:.4f} | "
        f"RMSE={metrics['RMSE']:.4f} | "
        f"R2={metrics['R2']:.4f}"
    )


# =========================================================
# 7. GABUNGKAN PREDIKSI
# =========================================================

predictions_df = prediction_frames[0]

for frame in prediction_frames[1:]:
    predictions_df = predictions_df.merge(
        frame.drop(
            columns=[
                "received_at",
                "service_name",
                "actual_duration_hours",
            ]
        ),
        on="order_code",
        how="inner",
        validate="one_to_one",
    )

assert len(predictions_df) == 685

predictions_df["baseline_error"] = (
    predictions_df["predicted_baseline_hours"]
    - predictions_df["actual_duration_hours"]
)

predictions_df["cyclic_log_error"] = (
    predictions_df["predicted_cyclic_log_combined_hours"]
    - predictions_df["actual_duration_hours"]
)

predictions_df["prediction_difference"] = (
    predictions_df["predicted_cyclic_log_combined_hours"]
    - predictions_df["predicted_baseline_hours"]
)

predictions_df["absolute_error_baseline"] = (
    predictions_df["baseline_error"].abs()
)

predictions_df["absolute_error_cyclic_log"] = (
    predictions_df["cyclic_log_error"].abs()
)

predictions_df["better_model"] = np.select(
    [
        predictions_df["absolute_error_baseline"]
        < predictions_df["absolute_error_cyclic_log"],

        predictions_df["absolute_error_cyclic_log"]
        < predictions_df["absolute_error_baseline"],
    ],
    ["baseline", "cyclic_log_combined"],
    default="tie",
)

predictions_df.to_csv(
    REPORT_DIR / "validation_prediction_comparison.csv",
    index=False,
)


# =========================================================
# 8. METRIK KESELURUHAN
# =========================================================

overall_df = pd.DataFrame(overall_records)

overall_df.to_csv(
    METRIC_DIR / "feature_comparison_overall.csv",
    index=False,
)


# =========================================================
# 9. PERBANDINGAN PER LAYANAN
# =========================================================

service_records = []

for service, group in predictions_df.groupby("service_name"):

    for model_name, error_col in [
        ("baseline", "baseline_error"),
        ("cyclic_log_combined", "cyclic_log_error"),
    ]:

        actual = group["actual_duration_hours"]
        predicted = (
            group["predicted_baseline_hours"]
            if model_name == "baseline"
            else group["predicted_cyclic_log_combined_hours"]
        )

        service_records.append({
            "service_name": service,
            "model": model_name,
            "n": len(group),
            "actual_mean": actual.mean(),
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
            "mean_error": (predicted - actual).mean(),
        })

service_df = pd.DataFrame(service_records)

service_df.to_csv(
    METRIC_DIR / "feature_comparison_by_service.csv",
    index=False,
)


# =========================================================
# 10. AUDIT DURASI PANJANG >= 60 JAM
# =========================================================

long_df = predictions_df[
    predictions_df["actual_duration_hours"] >= 60
].copy()

long_records = []

for model_name, error_col in [
    ("baseline", "baseline_error"),
    ("cyclic_log_combined", "cyclic_log_error"),
]:

    predicted_col = (
        "predicted_baseline_hours"
        if model_name == "baseline"
        else "predicted_cyclic_log_combined_hours"
    )

    actual = long_df["actual_duration_hours"]
    predicted = long_df[predicted_col]

    long_records.append({
        "model": model_name,
        "n": len(long_df),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "mean_error": (predicted - actual).mean(),
        "underprediction_count": int(
            (predicted < actual).sum()
        ),
        "overprediction_count": int(
            (predicted > actual).sum()
        ),
    })

long_metrics_df = pd.DataFrame(long_records)

long_metrics_df.to_csv(
    METRIC_DIR / "feature_comparison_long_duration.csv",
    index=False,
)


# =========================================================
# 11. AUDIT ARAH KESALAHAN
# =========================================================

direction_records = []

for model_name, error_col in [
    ("baseline", "baseline_error"),
    ("cyclic_log_combined", "cyclic_log_error"),
]:

    error = predictions_df[error_col]

    direction_records.append({
        "model": model_name,
        "n": len(error),
        "underprediction_count": int((error < 0).sum()),
        "overprediction_count": int((error > 0).sum()),
        "exact_prediction_count": int((error == 0).sum()),
        "mean_error": error.mean(),
        "median_error": error.median(),
        "P90_absolute_error": error.abs().quantile(0.90),
        "P95_absolute_error": error.abs().quantile(0.95),
        "max_absolute_error": error.abs().max(),
    })

direction_df = pd.DataFrame(direction_records)

direction_df.to_csv(
    METRIC_DIR / "feature_comparison_error_direction.csv",
    index=False,
)


# =========================================================
# 12. RINGKASAN
# =========================================================

better_counts = predictions_df["better_model"].value_counts()

summary_lines = [
    "DURATION FEATURE EXPERIMENT COMPARISON",
    "",
    f"Training rows: {len(train_df)}",
    f"Validation rows: {len(val_df)}",
    f"Long duration orders (>=60 hours): {len(long_df)}",
    "",
    "OVERALL METRICS",
    overall_df.round(4).to_string(index=False),
    "",
    "LONG DURATION METRICS",
    long_metrics_df.round(4).to_string(index=False),
    "",
    "ERROR DIRECTION",
    direction_df.round(4).to_string(index=False),
    "",
    "PER-ORDER WIN COUNTS",
    better_counts.to_string(),
    "",
    "Test data was not used.",
]

summary_text = "\n".join(summary_lines)

with open(
    REPORT_DIR / "feature_comparison_summary.txt",
    "w",
    encoding="utf-8",
) as f:
    f.write(summary_text)

print("\n===== OVERALL COMPARISON =====")
print(overall_df.round(4).to_string(index=False))

print("\n===== LONG DURATION COMPARISON =====")
print(long_metrics_df.round(4).to_string(index=False))

print("\n===== ERROR DIRECTION =====")
print(direction_df.round(4).to_string(index=False))

print("\n===== PER-ORDER WIN COUNTS =====")
print(better_counts.to_string())

print("\nAudit selesai.")
print("Output:", EXP20_DIR)
print("Test tidak digunakan.")
print("Dataset sumber tidak diubah.")
