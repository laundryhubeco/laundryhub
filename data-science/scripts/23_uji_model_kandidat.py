
import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# =====================================================
# 1. PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "dataset" / "daily_orders.csv"
RESULT_DIR = BASE_DIR / "results"

MODEL_RIDGE = RESULT_DIR / "order_forecasting_ridge.joblib"
MODEL_WEIGHTED = RESULT_DIR / "order_forecasting_weighted_ridge.joblib"


# =====================================================
# 2. MEMBACA DATA
# =====================================================

df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)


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
# 4. MENGAMBIL DATA TERAKHIR
# =====================================================

data = df.dropna().copy()

ridge_bundle = joblib.load(MODEL_RIDGE)
weighted_bundle = joblib.load(MODEL_WEIGHTED)

features = ridge_bundle["features"]

X_terakhir = data[features].tail(1)
tanggal = data["date"].iloc[-1]


# =====================================================
# 5. PREDIKSI
# =====================================================

pred_ridge = ridge_bundle["model"].predict(X_terakhir)[0]

pred_weighted = (
    weighted_bundle["model"].predict(X_terakhir)[0]
)

print("=" * 55)
print("PENGUJIAN MODEL KANDIDAT")
print("=" * 55)

print("\nTanggal data terakhir:", tanggal.date())
print("Prediksi untuk:", (tanggal + pd.Timedelta(days=1)).date())

print("\nRidge Biasa:")
print("Prediksi desimal:", round(pred_ridge, 3))
print("Prediksi pesanan:", max(0, round(pred_ridge)))

print("\nWeighted Ridge:")
print("Prediksi desimal:", round(pred_weighted, 3))
print("Prediksi pesanan:", max(0, round(pred_weighted)))


# =====================================================
# 6. MEMERIKSA KONSISTENSI MODEL
# =====================================================

print("\n========== PEMERIKSAAN MODEL ==========")

for nama, bundle in [
    ("Ridge Biasa", ridge_bundle),
    ("Weighted Ridge", weighted_bundle)
]:
    print("\n", nama)
    print("Nama model:", bundle["model_name"])
    print("Jumlah fitur:", len(bundle["features"]))
    print("Alpha:", bundle["alpha"])
    print("Jumlah data training:", bundle["training_rows"])
    print("Versi:", bundle["version"])

    assert len(bundle["features"]) == 14
    assert bundle["target"] == "total_orders"

print("\nKedua model berhasil dimuat dan diuji.")
