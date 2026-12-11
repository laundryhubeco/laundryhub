
# ==================================================
# MODEL 1 - ORDER FORECASTING
# LaundryHub
# ==================================================

import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==================================================
# 1. MENENTUKAN PATH
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# ==================================================
# 2. MEMBACA DATASET
# ==================================================

df = pd.read_csv(DATA_PATH, parse_dates=["date"])

df = df.sort_values("date").reset_index(drop=True)

print("========== INFORMASI DATA ==========")
print("Jumlah data:", len(df))
print("Periode:", df["date"].min(), "sampai", df["date"].max())

# ==================================================
# 3. FEATURE ENGINEERING
# ==================================================

# Fitur tren waktu
df["trend"] = np.arange(len(df))

# Fitur historis jumlah pesanan
df["lag_1"] = df["total_orders"].shift(1)
df["lag_7"] = df["total_orders"].shift(7)

# Rata-rata jumlah pesanan 7 hari sebelumnya
df["rolling_mean_7"] = (
    df["total_orders"]
    .shift(1)
    .rolling(window=7)
    .mean()
)

# ==================================================
# 4. MENENTUKAN FITUR DAN TARGET
# ==================================================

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

target = "total_orders"

data = df.dropna(subset=features).copy()

X = data[features]
y = data[target]

print("\nJumlah data setelah feature engineering:", len(data))

# ==================================================
# 5. MEMBAGI DATA TRAINING DAN TESTING
# ==================================================

split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\n========== PEMBAGIAN DATA ==========")
print("Data training:", len(X_train))
print("Data testing :", len(X_test))

# ==================================================
# 6. BASELINE SEASONAL NAIVE
# ==================================================

baseline_pred = data["lag_7"].iloc[split_index:].values

baseline_mae = mean_absolute_error(
    y_test, baseline_pred
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_pred)
)

# ==================================================
# 7. TRAINING RANDOM FOREST
# ==================================================

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=2,
    random_state=42
)

model.fit(X_train, y_train)

# ==================================================
# 8. PREDIKSI DATA TESTING
# ==================================================

y_pred = model.predict(X_test)

# Jumlah pesanan tidak mungkin negatif
y_pred = np.maximum(0, np.rint(y_pred))

# ==================================================
# 9. EVALUASI MODEL
# ==================================================

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

print("\n========== HASIL EVALUASI ==========")

print("\nBASELINE SEASONAL NAIVE")
print("MAE :", round(baseline_mae, 2))
print("RMSE:", round(baseline_rmse, 2))

print("\nRANDOM FOREST")
print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))

# ==================================================
# 10. PERBANDINGAN HASIL PREDIKSI
# ==================================================

hasil = pd.DataFrame({
    "tanggal": data["date"].iloc[split_index:].values,
    "aktual": y_test.values,
    "baseline": baseline_pred,
    "prediksi_random_forest": y_pred
})

print("\n========== CONTOH HASIL PREDIKSI ==========")
print(hasil.head(10).to_string(index=False))


# ==================================================
# 10B. VISUALISASI AKTUAL VS PREDIKSI
# ==================================================

import matplotlib.pyplot as plt

plt.figure(figsize=(14, 5))

plt.plot(
    hasil["tanggal"],
    hasil["aktual"],
    label="Aktual",
    marker="o",
    linewidth=2
)

plt.plot(
    hasil["tanggal"],
    hasil["prediksi_random_forest"],
    label="Prediksi Random Forest",
    marker="o",
    linewidth=2
)

plt.title("Aktual vs Prediksi Jumlah Pesanan Laundry")
plt.xlabel("Tanggal")
plt.ylabel("Jumlah Pesanan")
plt.legend()
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()

# Simpan grafik
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.savefig(
    FIG_DIR / "aktual_vs_prediksi_order.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("\nGrafik berhasil disimpan!")
print(FIG_DIR / "aktual_vs_prediksi_order.png")

print("\nRINGKASAN SELISIH PREDIKSI")
print("Rata-rata aktual:", round(hasil["aktual"].mean(), 2))
print("Rata-rata prediksi:", round(hasil["prediksi_random_forest"].mean(), 2))
print("Selisih rata-rata:", round(
    (hasil["aktual"] - hasil["prediksi_random_forest"]).mean(), 2
))


# ==================================================
# 10C. ANALISIS ERROR PREDIKSI
# ==================================================

hasil["error"] = (
    hasil["aktual"] - hasil["prediksi_random_forest"]
)

print("\n========== ANALISIS ERROR ==========")

print("Rata-rata error:", round(hasil["error"].mean(), 2))
print("Error terbesar:", round(hasil["error"].max(), 2))
print("Error terkecil:", round(hasil["error"].min(), 2))

print(
    "\nJumlah prediksi terlalu rendah:",
    (hasil["error"] > 0).sum()
)

print(
    "Jumlah prediksi terlalu tinggi:",
    (hasil["error"] < 0).sum()
)

print("\nTanggal dengan error terbesar:")

print(
    hasil.assign(abs_error=hasil["error"].abs())
    .nlargest(5, "abs_error")
    [["tanggal", "aktual", "prediksi_random_forest", "error"]]
    .to_string(index=False)
)


# ==================================================
# 10D. FEATURE IMPORTANCE
# ==================================================

importance = pd.DataFrame({
    "fitur": features,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    by="importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance.to_string(index=False))

# Visualisasi feature importance
plt.figure(figsize=(10, 6))

plt.barh(
    importance["fitur"],
    importance["importance"]
)

plt.title("Feature Importance - Random Forest")
plt.xlabel("Tingkat Kepentingan Fitur")
plt.ylabel("Fitur")
plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    FIG_DIR / "feature_importance_order.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# ==================================================
# 11. MENYIMPAN MODEL
# ==================================================

joblib.dump(
    {
        "model": model,
        "features": features
    },
    MODEL_DIR / "order_forecasting.joblib"
)

print("\nModel berhasil disimpan!")
print("Lokasi:", MODEL_DIR / "order_forecasting.joblib")
