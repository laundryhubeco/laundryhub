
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


# =====================================================
# 2. MEMBACA DATA
# =====================================================

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

print("=" * 55)
print("TRAINING MODEL KANDIDAT ORDER FORECASTING")
print("=" * 55)

print("\nJumlah data:", len(df))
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
print("Jumlah data:", len(data))
print("Jumlah fitur:", len(features))
print("Tanggal awal:", data["date"].min())
print("Tanggal akhir:", data["date"].max())


# =====================================================
# 6. MEMBUAT DUA MODEL
# =====================================================

model_ridge = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=10))
])

model_weighted = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=10))
])


# =====================================================
# 7. TRAINING RIDGE BIASA
# =====================================================

print("\n========== TRAINING RIDGE BIASA ==========")

model_ridge.fit(X, y)

pred_ridge = model_ridge.predict(X)

mae_ridge = mean_absolute_error(y, pred_ridge)
rmse_ridge = np.sqrt(mean_squared_error(y, pred_ridge))
r2_ridge = r2_score(y, pred_ridge)

print("MAE training:", round(mae_ridge, 3))
print("RMSE training:", round(rmse_ridge, 3))
print("R2 training:", round(r2_ridge, 3))


# =====================================================
# 8. TRAINING WEIGHTED RIDGE
# =====================================================

print("\n========== TRAINING WEIGHTED RIDGE ==========")

sample_weight = np.where(y >= 20, 2.0, 1.0)

model_weighted.fit(
    X,
    y,
    ridge__sample_weight=sample_weight
)

pred_weighted = model_weighted.predict(X)

mae_weighted = mean_absolute_error(y, pred_weighted)
rmse_weighted = np.sqrt(
    mean_squared_error(y, pred_weighted)
)
r2_weighted = r2_score(y, pred_weighted)

print("MAE training:", round(mae_weighted, 3))
print("RMSE training:", round(rmse_weighted, 3))
print("R2 training:", round(r2_weighted, 3))


# =====================================================
# 9. MENYIMPAN KEDUA MODEL
# =====================================================

metadata_umum = {
    "features": features,
    "alpha": 10,
    "training_rows": len(data),
    "training_start_date": str(data["date"].min().date()),
    "training_end_date": str(data["date"].max().date()),
    "dataset_start_date": str(df["date"].min().date()),
    "dataset_end_date": str(df["date"].max().date()),
    "target": "total_orders",
    "version": "1.1",
    "training_type": "full_dataset"
}

bundle_ridge = {
    "model": model_ridge,
    "model_name": "Ridge Regression",
    "sample_weight_rule": "none",
    **metadata_umum
}

bundle_weighted = {
    "model": model_weighted,
    "model_name": "Weighted Ridge Regression",
    "sample_weight_rule": "total_orders >= 20 receives weight 2, otherwise 1",
    **metadata_umum
}

path_ridge = RESULT_DIR / "order_forecasting_ridge.joblib"
path_weighted = RESULT_DIR / "order_forecasting_weighted_ridge.joblib"

joblib.dump(bundle_ridge, path_ridge)
joblib.dump(bundle_weighted, path_weighted)


# =====================================================
# 10. MENYIMPAN PERBANDINGAN TRAINING
# =====================================================

hasil = pd.DataFrame([
    {
        "model": "Ridge Regression",
        "alpha": 10,
        "MAE_training": mae_ridge,
        "RMSE_training": rmse_ridge,
        "R2_training": r2_ridge,
        "model_file": path_ridge.name
    },
    {
        "model": "Weighted Ridge Regression",
        "alpha": 10,
        "MAE_training": mae_weighted,
        "RMSE_training": rmse_weighted,
        "R2_training": r2_weighted,
        "model_file": path_weighted.name
    }
])

hasil.to_csv(
    RESULT_DIR / "perbandingan_training_model_kandidat.csv",
    index=False
)


# =====================================================
# 11. SELESAI
# =====================================================

print("\n========== MODEL KANDIDAT BERHASIL DISIMPAN ==========")

print("\n", hasil.to_string(index=False))

print("\nFile model:")
print(path_ridge)
print(path_weighted)

print("\nCatatan:")
print("Nilai evaluasi di atas merupakan metrik training,")
print("bukan ukuran performa pada data baru.")
print("Pemilihan model tetap mengacu pada hasil validasi.")
