
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from datetime import datetime

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =====================================================
# 1. PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders.csv"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = RESULT_DIR / "order_forecasting_final.joblib"


# =====================================================
# 2. MEMBACA DATA
# =====================================================

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date").reset_index(drop=True)

print("========== INFORMASI DATA ==========")
print("Jumlah data:", len(df))
print("Periode:", df["date"].min(), "sampai", df["date"].max())


# =====================================================
# 3. FEATURE ENGINEERING
# =====================================================

df["trend"] = np.arange(len(df))

df["lag_1"] = df["total_orders"].shift(1)
df["lag_7"] = df["total_orders"].shift(7)
df["lag_14"] = df["total_orders"].shift(14)

df["rolling_mean_7"] = (
    df["total_orders"].shift(1).rolling(7).mean()
)

df["rolling_mean_14"] = (
    df["total_orders"].shift(1).rolling(14).mean()
)

df["rolling_std_7"] = (
    df["total_orders"].shift(1).rolling(7).std()
)

df["rolling_max_7"] = (
    df["total_orders"].shift(1).rolling(7).max()
)


# =====================================================
# 4. FITUR MODEL
# =====================================================

features = [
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


# =====================================================
# 5. MENYIAPKAN DATA TRAINING
# =====================================================

data = df.dropna(subset=features).copy()

X = data[features]
y = data["total_orders"]

print("\n========== DATA TRAINING ==========")
print("Jumlah data training:", len(data))
print("Jumlah fitur:", len(features))
print("Tanggal awal:", data["date"].min())
print("Tanggal akhir:", data["date"].max())


# =====================================================
# 6. MEMBUAT MODEL FINAL
# =====================================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=10))
])


# =====================================================
# 7. TRAINING SELURUH DATA
# =====================================================

print("\n========== PROSES TRAINING ==========")

model.fit(X, y)

prediksi_training = model.predict(X)

mae = mean_absolute_error(y, prediksi_training)

rmse = np.sqrt(
    mean_squared_error(y, prediksi_training)
)

r2 = r2_score(y, prediksi_training)

print("Training selesai.")
print("MAE training:", round(mae, 3))
print("RMSE training:", round(rmse, 3))
print("R2 training:", round(r2, 3))


# =====================================================
# 8. MENYIMPAN MODEL DAN METADATA
# =====================================================

model_bundle = {
    "model": model,
    "features": features,
    "model_name": "Ridge Regression",
    "alpha": 10,
    "training_rows": len(data),
    "training_start_date": str(data["date"].min().date()),
    "training_end_date": str(data["date"].max().date()),
    "dataset_start_date": str(df["date"].min().date()),
    "dataset_end_date": str(df["date"].max().date()),
    "target": "total_orders",
    "version": "1.0"
}

joblib.dump(model_bundle, MODEL_PATH)


# =====================================================
# 9. MENYIMPAN INFORMASI TRAINING
# =====================================================

info = pd.DataFrame([{
    "model": "Ridge Regression",
    "alpha": 10,
    "jumlah_data_training": len(data),
    "jumlah_fitur": len(features),
    "training_start_date": data["date"].min(),
    "training_end_date": data["date"].max(),
    "MAE_training": mae,
    "RMSE_training": rmse,
    "R2_training": r2,
    "model_file": MODEL_PATH.name
}])

info.to_csv(
    RESULT_DIR / "informasi_model_final.csv",
    index=False
)


print("\n========== MODEL FINAL BERHASIL DISIMPAN ==========")
print("Lokasi:", MODEL_PATH)
print("Fitur:", features)
print("Versi:", model_bundle["version"])