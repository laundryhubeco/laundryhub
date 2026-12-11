
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================================
# 1. PATH DAN KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders.csv"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = RESULT_DIR / "hasil_backtesting_order_forecasting.csv"

ALPHA = 10
TEST_RATIO = 0.20


# =====================================================
# 2. MEMBACA DATA
# =====================================================

df = pd.read_csv(DATA_PATH, parse_dates=["date"])

df = df.sort_values("date").reset_index(drop=True)

print("========== INFORMASI DATA ==========")
print("Jumlah data:", len(df))
print("Periode:", df["date"].min().date(),
      "sampai", df["date"].max().date())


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

data = df.dropna(subset=features).copy()

print("\n========== DATA MODEL ==========")
print("Jumlah data setelah feature engineering:", len(data))


# =====================================================
# 5. MENENTUKAN PERIODE PENGUJIAN
# =====================================================

split_index = int(len(data) * (1 - TEST_RATIO))

test_data = data.iloc[split_index:].copy()

print("\n========== PEMBAGIAN DATA ==========")
print("Data training awal:", split_index)
print("Data pengujian:", len(test_data))
print("Tanggal awal pengujian:",
      test_data["date"].min().date())
print("Tanggal akhir pengujian:",
      test_data["date"].max().date())


# =====================================================
# 6. WALK-FORWARD BACKTESTING
# =====================================================

hasil = []

for idx in test_data.index:

    # Data training hanya sampai satu hari sebelum
    # tanggal yang sedang diprediksi.
    train_data = data.loc[data.index < idx].copy()

    X_train = train_data[features]
    y_train = train_data["total_orders"]

    # Membentuk model
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=ALPHA))
    ])

    # Training ulang dengan data yang tersedia
    model.fit(X_train, y_train)

    # Data fitur tanggal yang akan diprediksi
    X_test = data.loc[[idx], features]

    # Prediksi satu hari ke depan
    prediksi_raw = float(model.predict(X_test)[0])

    prediksi = max(0, int(np.rint(prediksi_raw)))

    aktual = int(data.loc[idx, "total_orders"])

    # Baseline: menggunakan pesanan 7 hari sebelumnya
    prediksi_naive = int(data.loc[idx, "lag_7"])

    hasil.append({
        "date": data.loc[idx, "date"],
        "actual_orders": aktual,
        "predicted_orders_raw": prediksi_raw,
        "predicted_orders": prediksi,
        "naive_lag_7": prediksi_naive,
        "absolute_error": abs(aktual - prediksi_raw),
        "training_rows": len(train_data)
    })


# =====================================================
# 7. MENYIAPKAN HASIL
# =====================================================

hasil_df = pd.DataFrame(hasil)

y_actual = hasil_df["actual_orders"]
y_pred = hasil_df["predicted_orders_raw"]
y_naive = hasil_df["naive_lag_7"]


# =====================================================
# 8. EVALUASI MODEL
# =====================================================

mae = mean_absolute_error(y_actual, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_actual, y_pred)
)

r2 = r2_score(y_actual, y_pred)

mae_naive = mean_absolute_error(y_actual, y_naive)

rmse_naive = np.sqrt(
    mean_squared_error(y_actual, y_naive)
)

bias = float((y_pred - y_actual).mean())

print("\n========== HASIL EVALUASI ==========")

print("\nRidge Regression:")
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2:", round(r2, 3))
print("Bias:", round(bias, 3))

print("\nBaseline Seasonal Naive (Lag 7):")
print("MAE:", round(mae_naive, 3))
print("RMSE:", round(rmse_naive, 3))


# =====================================================
# 9. ANALISIS HASIL
# =====================================================
prediksi_bulat = hasil_df["predicted_orders"]

print("\n========== ANALISIS PREDIKSI ==========")

print(
    "Jumlah prediksi:",
    len(hasil_df)
)

print("Prediksi lebih rendah:",
      int((prediksi_bulat < y_actual).sum()))

print("Prediksi lebih tinggi:",
      int((prediksi_bulat > y_actual).sum()))

print("Prediksi sama:",
      int((prediksi_bulat == y_actual).sum()))

# =====================================================
# 10. MENYIMPAN HASIL
# =====================================================

hasil_df.to_csv(OUTPUT_PATH, index=False)

print("\n========== BACKTESTING SELESAI ==========")
print("File hasil:", OUTPUT_PATH)

print("\n========== 10 HASIL TERAKHIR ==========")
print(
    hasil_df.tail(10).to_string(index=False)
)
