
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =====================================================
# 1. PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "results" / "hasil_backtesting_order_forecasting.csv"


# =====================================================
# 2. MEMBACA HASIL BACKTESTING
# =====================================================

df = pd.read_csv(DATA_PATH, parse_dates=["date"])

df["error"] = (
    df["predicted_orders"] - df["actual_orders"]
)

df["absolute_error"] = df["error"].abs()

# Kelompok permintaan
df["demand_category"] = np.where(
    df["actual_orders"] >= 20,
    "Pesanan Tinggi (>=20)",
    "Pesanan Normal (<20)"
)


# =====================================================
# 3. EVALUASI KESELURUHAN
# =====================================================

print("========== EVALUASI KESELURUHAN ==========")

print("Jumlah hari:", len(df))

print(
    "MAE prediksi dibulatkan:",
    round(df["absolute_error"].mean(), 3)
)

print(
    "Bias prediksi dibulatkan:",
    round(df["error"].mean(), 3)
)


# =====================================================
# 4. EVALUASI BERDASARKAN KATEGORI
# =====================================================

print("\n========== EVALUASI BERDASARKAN KATEGORI ==========")

for category, group in df.groupby("demand_category"):

    actual = group["actual_orders"]
    predicted = group["predicted_orders"]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    bias = (predicted - actual).mean()

    under = int((predicted < actual).sum())
    over = int((predicted > actual).sum())
    equal = int((predicted == actual).sum())

    print(f"\n{category}")
    print("Jumlah hari:", len(group))
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("Bias:", round(bias, 3))
    print("Underprediction:", under)
    print("Overprediction:", over)
    print("Prediksi sama:", equal)


# =====================================================
# 5. MENAMPILKAN KESALAHAN TERBESAR
# =====================================================

print("\n========== 10 KESALAHAN TERBESAR ==========")

worst = df.sort_values(
    "absolute_error",
    ascending=False
).head(10)

print(
    worst[
        [
            "date",
            "actual_orders",
            "predicted_orders",
            "error",
            "absolute_error",
            "demand_category"
        ]
    ].to_string(index=False)
)
