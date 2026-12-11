
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline


# =====================================================
# 1. KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders_real_supabase.csv"

MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "day_of_week",
    "is_weekend",
    "is_month_start",
    "month",
    "is_holiday_closed",
    "is_pre_lebaran",
    "trend",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "lag_14",
    "rolling_mean_14",
    "rolling_std_7",
    "rolling_max_7"
]

TARGET = "total_orders"

ALPHA = 10
HIGH_ORDER_THRESHOLD = 20

WEIGHT_CANDIDATES = [1.0, 1.5, 2.0, 3.0]

N_SPLITS = 2
TEST_SIZE = 30

print("=" * 65)
print("FINAL TRAINING MODEL 1 - LAUNDRYHUB")
print("=" * 65)


# =====================================================
# 2. MEMBACA DATA HISTORIS
# =====================================================

df = pd.read_csv(DATA_PATH, parse_dates=["date"])

df = df.sort_values("date").reset_index(drop=True)

print("\n========== DATASET ==========")

print("Jumlah data awal:", len(df))
print("Periode:", df["date"].min().date(),
      "sampai", df["date"].max().date())

if TARGET not in df.columns:
    raise ValueError(f"Target {TARGET} tidak ditemukan.")


# =====================================================
# 3. VALIDASI SUMBER DATA
# =====================================================

if "synthetic_orders" in df.columns:
    if df["synthetic_orders"].fillna(0).sum() != 0:
        raise ValueError(
            "Dataset masih mengandung pesanan sintetis."
        )

if "web_orders" in df.columns:
    if df["web_orders"].fillna(0).sum() != 0:
        raise ValueError(
            "Dataset masih mengandung pesanan web."
        )

if df["date"].duplicated().any():
    raise ValueError("Tanggal duplikat ditemukan.")

if not df["date"].is_monotonic_increasing:
    raise ValueError("Tanggal belum terurut.")

print("Pemeriksaan data historis: LULUS")


# =====================================================
# 4. FEATURE ENGINEERING
# =====================================================

calendar_features = [
    "day_of_week",
    "is_weekend",
    "is_month_start",
    "month",
    "is_holiday_closed",
    "is_pre_lebaran"
]

missing_calendar = [
    col for col in calendar_features
    if col not in df.columns
]

if missing_calendar:
    raise ValueError(
        f"Fitur kalender tidak ditemukan: {missing_calendar}"
    )

df["trend"] = np.arange(len(df))

y_shift = df[TARGET].shift(1)

df["lag_1"] = df[TARGET].shift(1)
df["lag_7"] = df[TARGET].shift(7)
df["lag_14"] = df[TARGET].shift(14)

df["rolling_mean_7"] = (
    y_shift.rolling(window=7).mean()
)

df["rolling_mean_14"] = (
    y_shift.rolling(window=14).mean()
)

df["rolling_std_7"] = (
    y_shift.rolling(window=7).std()
)

df["rolling_max_7"] = (
    y_shift.rolling(window=7).max()
)


# =====================================================
# 5. VALIDASI FITUR
# =====================================================

model_data = df.dropna(
    subset=FEATURES + [TARGET]
).copy()

X = model_data[FEATURES].astype(float)
y = model_data[TARGET].astype(float)

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Fitur mengandung nilai tidak valid.")

if not np.isfinite(y.to_numpy()).all():
    raise ValueError("Target mengandung nilai tidak valid.")

if (y < 0).any():
    raise ValueError("Target mengandung nilai negatif.")

print("\n========== FEATURE ENGINEERING ==========")

print("Jumlah data setelah feature engineering:", len(model_data))
print("Jumlah fitur:", len(FEATURES))
print("Jumlah target:", len(y))

print(
    "Periode modeling:",
    model_data["date"].min().date(),
    "sampai",
    model_data["date"].max().date()
)

print("\nDaftar fitur:")
for feature in FEATURES:
    print("-", feature)


# =====================================================
# 6. FUNGSI MEMBUAT MODEL
# =====================================================

def create_model():

    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=ALPHA))
    ])


def create_sample_weight(y_train, weight_high):

    return np.where(
        y_train.to_numpy() >= HIGH_ORDER_THRESHOLD,
        weight_high,
        1.0
    )


def evaluate_predictions(actual, predicted):

    # Menyamakan aturan prediksi dengan evaluasi sebelumnya.
    predicted = np.maximum(
        0,
        np.rint(predicted)
    )

    actual = np.asarray(actual)

    absolute_error = np.abs(actual - predicted)

    mae = absolute_error.mean()

    rmse = np.sqrt(
        np.mean((actual - predicted) ** 2)
    )

    nonzero = actual != 0

    if nonzero.sum() > 0:
        mape = (
            absolute_error[nonzero] / actual[nonzero]
        ).mean() * 100
    else:
        mape = np.nan

    return mae, rmse, mape


# =====================================================
# 7. TIME SERIES CROSS-VALIDATION
#    PEMILIHAN BOBOT FINAL
# =====================================================

print("\n========== PEMILIHAN BOBOT FINAL ==========")

tscv = TimeSeriesSplit(
    n_splits=N_SPLITS,
    test_size=TEST_SIZE
)

weight_results = []

for weight_high in WEIGHT_CANDIDATES:

    fold_mae = []
    fold_rmse = []
    fold_mape = []

    for fold, (train_idx, test_idx) in enumerate(
        tscv.split(X),
        start=1
    ):

        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]

        X_test = X.iloc[test_idx]
        y_test = y.iloc[test_idx]

        sample_weight = create_sample_weight(
            y_train,
            weight_high
        )

        model = create_model()

        model.fit(
            X_train,
            y_train,
            ridge__sample_weight=sample_weight
        )

        prediction = model.predict(X_test)

        mae, rmse, mape = evaluate_predictions(
            y_test.to_numpy(),
            prediction
        )

        fold_mae.append(mae)
        fold_rmse.append(rmse)
        fold_mape.append(mape)

    weight_results.append({
        "Weight_High": weight_high,
        "MAE_Rata_Rata": np.mean(fold_mae),
        "RMSE_Rata_Rata": np.mean(fold_rmse),
        "MAPE_Rata_Rata": np.mean(fold_mape)
    })


weight_df = pd.DataFrame(weight_results)

weight_df = weight_df.sort_values(
    ["MAE_Rata_Rata", "RMSE_Rata_Rata"]
).reset_index(drop=True)

print(weight_df.round(3).to_string(index=False))

selected_weight = float(
    weight_df.iloc[0]["Weight_High"]
)

print("\nBobot final terpilih:", selected_weight)


# =====================================================
# 8. MELATIH RIDGE BASELINE FINAL
# =====================================================

print("\n========== TRAINING RIDGE BASELINE ==========")

ridge_final = create_model()

ridge_final.fit(X, y)

ridge_prediction = ridge_final.predict(X)

ridge_train_metrics = evaluate_predictions(
    y.to_numpy(),
    ridge_prediction
)

print("Jumlah data training:", len(X))
print("MAE training:", round(ridge_train_metrics[0], 3))
print("RMSE training:", round(ridge_train_metrics[1], 3))
print("MAPE training:", round(ridge_train_metrics[2], 3))


# =====================================================
# 9. MELATIH WEIGHTED RIDGE FINAL
# =====================================================

print("\n========== TRAINING WEIGHTED RIDGE ==========")

final_sample_weight = create_sample_weight(
    y,
    selected_weight
)

weighted_final = create_model()

weighted_final.fit(
    X,
    y,
    ridge__sample_weight=final_sample_weight
)

weighted_prediction = weighted_final.predict(X)

weighted_train_metrics = evaluate_predictions(
    y.to_numpy(),
    weighted_prediction
)

print("Jumlah data training:", len(X))
print("Bobot pesanan tinggi:", selected_weight)
print("MAE training:", round(weighted_train_metrics[0], 3))
print("RMSE training:", round(weighted_train_metrics[1], 3))
print("MAPE training:", round(weighted_train_metrics[2], 3))


# =====================================================
# 10. MENYIMPAN MODEL DAN METADATA
# =====================================================

metadata = {
    "project": "LaundryHub",
    "model_stage": "Model 1 Final Training",
    "target": TARGET,
    "features": FEATURES,
    "alpha": ALPHA,
    "high_order_threshold": HIGH_ORDER_THRESHOLD,
    "selected_weight_high": selected_weight,
    "training_rows": len(model_data),
    "training_start": str(
        model_data["date"].min().date()
    ),
    "training_end": str(
        model_data["date"].max().date()
    ),
    "feature_engineering": {
        "trend": "np.arange(len(df))",
        "lag": [1, 7, 14],
        "rolling_windows": [7, 14],
        "rolling_source": "total_orders.shift(1)"
    }
}

ridge_bundle = {
    "model": ridge_final,
    "metadata": {
        **metadata,
        "model_name": "Ridge_Baseline"
    }
}

weighted_bundle = {
    "model": weighted_final,
    "metadata": {
        **metadata,
        "model_name": "Weighted_Ridge",
        "selected_weight_high": selected_weight
    }
}

ridge_path = MODEL_DIR / "order_forecasting_ridge_final.joblib"

weighted_path = (
    MODEL_DIR / "order_forecasting_weighted_ridge_final.joblib"
)

joblib.dump(ridge_bundle, ridge_path)

joblib.dump(weighted_bundle, weighted_path)


# =====================================================
# 11. MENYIMPAN HASIL PEMILIHAN BOBOT
# =====================================================

weight_result_path = (
    RESULT_DIR / "pemilihan_bobot_final_model1.csv"
)

weight_df.to_csv(
    weight_result_path,
    index=False
)


# =====================================================
# 12. RINGKASAN FINAL TRAINING
# =====================================================

summary = pd.DataFrame([
    {
        "Model": "Ridge_Baseline",
        "Training_Rows": len(X),
        "MAE_Training": ridge_train_metrics[0],
        "RMSE_Training": ridge_train_metrics[1],
        "MAPE_Training": ridge_train_metrics[2],
        "Weight_High": 1.0
    },
    {
        "Model": "Weighted_Ridge",
        "Training_Rows": len(X),
        "MAE_Training": weighted_train_metrics[0],
        "RMSE_Training": weighted_train_metrics[1],
        "MAPE_Training": weighted_train_metrics[2],
        "Weight_High": selected_weight
    }
])

summary_path = RESULT_DIR / "ringkasan_final_training_model1.csv"

summary.to_csv(summary_path, index=False)


# =====================================================
# 13. SELESAI
# =====================================================

print("\n========== MODEL BERHASIL DISIMPAN ==========")

print(ridge_path)
print(weighted_path)

print("\nFile hasil:")
print(weight_result_path)
print(summary_path)

print("\n========== RINGKASAN FINAL TRAINING ==========")

print(summary.round(3).to_string(index=False))

print("\n========== FINAL TRAINING SELESAI ==========")
