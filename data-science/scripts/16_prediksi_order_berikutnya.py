
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from datetime import timedelta


# =====================================================
# 1. PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders.csv"
MODEL_PATH = BASE_DIR / "results" / "order_forecasting_final.joblib"
OUTPUT_PATH = BASE_DIR / "results" / "prediksi_order_berikutnya.csv"


# =====================================================
# 2. MEMBACA DATA DAN MODEL
# =====================================================

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

model_bundle = joblib.load(MODEL_PATH)

model = model_bundle["model"]
features = model_bundle["features"]

print("========== INFORMASI DATA ==========")
print("Jumlah data:", len(df))
print("Tanggal terakhir:", df["date"].max().date())
print("Model:", model_bundle["model_name"])
print("Versi:", model_bundle["version"])


# =====================================================
# 3. VALIDASI DATA
# =====================================================

if df.empty:
    raise ValueError("Dataset kosong.")

if df["date"].duplicated().any():
    raise ValueError("Terdapat tanggal duplikat dalam dataset.")

last_date = df["date"].max()

if last_date.date() != pd.to_datetime(
    model_bundle["dataset_end_date"]
).date():
    raise ValueError(
        "Tanggal akhir dataset berbeda dengan dataset saat training. "
        "Periksa kembali model dan dataset."
    )

if len(df) < 14:
    raise ValueError("Minimal diperlukan 14 hari data historis.")

# Memastikan tanggal harian tidak terputus
expected_dates = pd.date_range(
    start=df["date"].min(),
    end=df["date"].max(),
    freq="D"
)

if len(expected_dates) != len(df):
    raise ValueError("Terdapat tanggal harian yang hilang.")

if not df["date"].reset_index(drop=True).equals(
    pd.Series(expected_dates, name="date")
):
    raise ValueError("Urutan tanggal dataset tidak konsisten.")


# =====================================================
# 4. MENENTUKAN TANGGAL PREDIKSI
# =====================================================

prediction_date = last_date + timedelta(days=1)

print("\n========== TANGGAL PREDIKSI ==========")
print("Tanggal terakhir aktual:", last_date.date())
print("Tanggal yang diprediksi:", prediction_date.date())


# =====================================================
# 5. FEATURE ENGINEERING
# =====================================================

historical_orders = df["total_orders"]

day_of_week = prediction_date.day_of_week

# Fitur kalender
is_weekend = int(day_of_week >= 5)
is_month_start = int(prediction_date.day <= 5)
month = prediction_date.month

# Mengikuti kalender sintetis pada Script 02
idul_fitri = pd.Timestamp("2026-03-20").date()

closed_dates = {
    idul_fitri,
    idul_fitri + timedelta(days=1)
}

pre_lebaran_dates = {
    idul_fitri - timedelta(days=i)
    for i in range(1, 15)
}

is_holiday_closed = int(
    prediction_date.date() in closed_dates
)

is_pre_lebaran = int(
    prediction_date.date() in pre_lebaran_dates
)

# Fitur trend mengikuti indeks dataset training
trend = len(df)

# Fitur lag
lag_1 = historical_orders.iloc[-1]
lag_7 = historical_orders.iloc[-7]
lag_14 = historical_orders.iloc[-14]

# Fitur rolling menggunakan data sebelum tanggal prediksi
rolling_mean_7 = historical_orders.tail(7).mean()
rolling_mean_14 = historical_orders.tail(14).mean()
rolling_std_7 = historical_orders.tail(7).std()
rolling_max_7 = historical_orders.tail(7).max()


# =====================================================
# 6. MENYIAPKAN DATA PREDIKSI
# =====================================================

input_data = pd.DataFrame([{
    "day_of_week": day_of_week,
    "is_weekend": is_weekend,
    "is_month_start": is_month_start,
    "month": month,
    "is_holiday_closed": is_holiday_closed,
    "is_pre_lebaran": is_pre_lebaran,
    "trend": trend,
    "lag_1": lag_1,
    "lag_7": lag_7,
    "rolling_mean_7": rolling_mean_7,
    "lag_14": lag_14,
    "rolling_mean_14": rolling_mean_14,
    "rolling_std_7": rolling_std_7,
    "rolling_max_7": rolling_max_7
}])

# Memastikan urutan fitur sama dengan saat training
input_data = input_data[features]


# =====================================================
# 7. MELAKUKAN PREDIKSI
# =====================================================

prediction_raw = float(model.predict(input_data)[0])

# Jumlah pesanan tidak mungkin negatif.
# Pembulatan dilakukan untuk tampilan jumlah pesanan.
prediction = max(0, int(np.rint(prediction_raw)))


# =====================================================
# 8. MENAMPILKAN HASIL
# =====================================================

print("\n========== HASIL PREDIKSI ==========")
print("Tanggal prediksi:", prediction_date.date())
print("Estimasi mentah:", round(prediction_raw, 3))
print("Estimasi jumlah pesanan:", prediction, "pesanan")

print("\n========== FITUR YANG DIGUNAKAN ==========")
print(input_data.T)


# =====================================================
# 9. MENYIMPAN HASIL PREDIKSI
# =====================================================

result = pd.DataFrame([{
    "prediction_date": prediction_date.date(),
    "predicted_orders": prediction,
    "prediction_raw": prediction_raw,
    "model_name": model_bundle["model_name"],
    "model_version": model_bundle["version"],
    "generated_at": pd.Timestamp.now()
}])

result.to_csv(OUTPUT_PATH, index=False)

print("\n========== PREDIKSI BERHASIL ==========")
print("File hasil:", OUTPUT_PATH)