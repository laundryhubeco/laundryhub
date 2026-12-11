# ==================================================
# EVALUASI MODEL ORDER FORECASTING
# LaundryHub
# Membandingkan RF Awal dan RF Tuning
# ==================================================

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==================================================
# 1. MENENTUKAN PATH
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders.csv"
MODEL_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "figures"

FIG_DIR.mkdir(exist_ok=True)

# ==================================================
# 2. MEMBACA DATASET
# ==================================================

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# ==================================================
# 3. FEATURE ENGINEERING
# ==================================================

df["trend"] = np.arange(len(df))
df["lag_1"] = df["total_orders"].shift(1)
df["lag_7"] = df["total_orders"].shift(7)

df["rolling_mean_7"] = (
    df["total_orders"]
    .shift(1)
    .rolling(window=7)
    .mean()
)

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
    "rolling_mean_7"
]

data = df.dropna(subset=features).copy()

X = data[features]
y = data["total_orders"]

# ==================================================
# 4. PEMBAGIAN DATA
# ==================================================

split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# ==================================================
# 5. MELATIH MODEL AWAL
# ==================================================

model_awal = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=2,
    random_state=42
)

model_awal.fit(X_train, y_train)

pred_awal = model_awal.predict(X_test)
pred_awal = np.maximum(0, np.rint(pred_awal))

# ==================================================
# 6. MEMUAT MODEL TUNING
# ==================================================

model_path = MODEL_DIR / "order_forecasting_tuned.joblib"

artifact = joblib.load(model_path)

model_tuning = artifact["model"]

pred_tuning = model_tuning.predict(X_test)
pred_tuning = np.maximum(0, np.rint(pred_tuning))

print("Konfigurasi model tuning:")
print(artifact["config"])

# ==================================================
# 7. MEMBUAT TABEL PERBANDINGAN
# ==================================================

hasil = pd.DataFrame({
    "tanggal": data["date"].iloc[split_index:].values,
    "aktual": y_test.values,
    "prediksi_rf_awal": pred_awal,
    "prediksi_rf_tuning": pred_tuning
})

hasil["error_rf_awal"] = (
    hasil["aktual"] - hasil["prediksi_rf_awal"]
)

hasil["error_rf_tuning"] = (
    hasil["aktual"] - hasil["prediksi_rf_tuning"]
)

hasil["abs_error_awal"] = hasil["error_rf_awal"].abs()
hasil["abs_error_tuning"] = hasil["error_rf_tuning"].abs()

print("\n========== PERBANDINGAN PREDIKSI ==========")
print(hasil.head(15).round(2).to_string(index=False))

# ==================================================
# 8. EVALUASI MODEL
# ==================================================

print("\n========== EVALUASI MODEL ==========")

for nama, prediksi in [
    ("RF AWAL", pred_awal),
    ("RF TUNING", pred_tuning)
]:

    mae = mean_absolute_error(y_test, prediksi)

    rmse = np.sqrt(
        mean_squared_error(y_test, prediksi)
    )

    print(f"\n{nama}")
    print("MAE :", round(mae, 2))
    print("RMSE:", round(rmse, 2))

# ==================================================
# 9. LIMA ERROR TERBESAR
# ==================================================

print("\n========== LIMA ERROR TERBESAR RF TUNING ==========")

top_error = hasil.nlargest(
    5,
    "abs_error_tuning"
)

print(
    top_error[
        [
            "tanggal",
            "aktual",
            "prediksi_rf_tuning",
            "error_rf_tuning"
        ]
    ].to_string(index=False)
)

# ==================================================
# 10. PERBANDINGAN ERROR
# ==================================================

lebih_baik = (
    hasil["abs_error_tuning"] < hasil["abs_error_awal"]
).sum()

sama = (
    hasil["abs_error_tuning"] == hasil["abs_error_awal"]
).sum()

lebih_buruk = (
    hasil["abs_error_tuning"] > hasil["abs_error_awal"]
).sum()

print("\n========== PERBANDINGAN ERROR PER HARI ==========")
print("Tuning lebih baik :", lebih_baik, "hari")
print("Hasil sama        :", sama, "hari")
print("Tuning lebih buruk:", lebih_buruk, "hari")

# ==================================================
# 11. VISUALISASI AKTUAL VS PREDIKSI
# ==================================================

plt.figure(figsize=(15, 6))

plt.plot(
    hasil["tanggal"],
    hasil["aktual"],
    label="Aktual",
    marker="o"
)

plt.plot(
    hasil["tanggal"],
    hasil["prediksi_rf_awal"],
    label="RF Awal",
    alpha=0.8
)

plt.plot(
    hasil["tanggal"],
    hasil["prediksi_rf_tuning"],
    label="RF Tuning",
    alpha=0.8
)

plt.title("Perbandingan Aktual dan Prediksi Order Laundry")
plt.xlabel("Tanggal")
plt.ylabel("Jumlah Pesanan")
plt.legend()
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIG_DIR / "perbandingan_rf_awal_tuning.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("\nGrafik berhasil disimpan!")
print(FIG_DIR / "perbandingan_rf_awal_tuning.png")

# ==================================================
# 12. MENYIMPAN HASIL EVALUASI
# ==================================================

hasil.to_csv(
    FIG_DIR / "hasil_perbandingan_rf.csv",
    index=False
)

print("\nHasil perbandingan berhasil disimpan!")
print(FIG_DIR / "hasil_perbandingan_rf.csv")
