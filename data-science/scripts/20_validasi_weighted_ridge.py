
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


# =====================================================
# 1. PATH DAN KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders.csv"
RESULT_DIR = BASE_DIR / "results"

OUTPUT_PATH = RESULT_DIR / "hasil_validasi_weighted_ridge.csv"

ALPHA = 10
HIGH_DEMAND_THRESHOLD = 20
HIGH_DEMAND_WEIGHT = 2.0

N_SPLITS = 4
TEST_SIZE = 30


# =====================================================
# 2. MEMBACA DATA
# =====================================================

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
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

data = df.dropna(subset=features).copy().reset_index(drop=True)


# =====================================================
# 5. WALK-FORWARD MULTI-FOLD
# =====================================================

splitter = TimeSeriesSplit(
    n_splits=N_SPLITS,
    test_size=TEST_SIZE
)

hasil = []

print("========== VALIDASI MULTI-FOLD ==========")

for fold, (train_idx, test_idx) in enumerate(
    splitter.split(data), start=1
):

    print(f"\nMemproses Fold {fold}...")

    for idx in test_idx:

        # Data hanya sampai sehari sebelum prediksi
        train_data = data.iloc[:idx].copy()

        X_train = train_data[features]
        y_train = train_data["total_orders"]

        X_test = data.iloc[[idx]][features]

        actual = int(data.loc[idx, "total_orders"])

        # Ridge biasa
        ridge_model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=ALPHA))
        ])

        ridge_model.fit(X_train, y_train)

        ridge_raw = float(
            ridge_model.predict(X_test)[0]
        )

        # Weighted Ridge
        weights = np.where(
            y_train >= HIGH_DEMAND_THRESHOLD,
            HIGH_DEMAND_WEIGHT,
            1.0
        )

        weighted_model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=ALPHA))
        ])

        weighted_model.fit(
            X_train,
            y_train,
            ridge__sample_weight=weights
        )

        weighted_raw = float(
            weighted_model.predict(X_test)[0]
        )

        hasil.append({
            "fold": fold,
            "date": data.loc[idx, "date"],
            "actual_orders": actual,
            "ridge_prediction": max(
                0, int(np.rint(ridge_raw))
            ),
            "weighted_prediction": max(
                0, int(np.rint(weighted_raw))
            ),
            "ridge_raw": ridge_raw,
            "weighted_raw": weighted_raw,
            "training_rows": len(train_data)
        })


# =====================================================
# 6. MENYIAPKAN HASIL
# =====================================================

result = pd.DataFrame(hasil)

result["category"] = np.where(
    result["actual_orders"] >= HIGH_DEMAND_THRESHOLD,
    "Pesanan Tinggi",
    "Pesanan Normal"
)


# =====================================================
# 7. FUNGSI EVALUASI
# =====================================================

def evaluate(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    bias = np.mean(predicted - actual)

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "Bias": round(bias, 3)
    }


# =====================================================
# 8. EVALUASI KESELURUHAN
# =====================================================

print("\n========== HASIL KESELURUHAN ==========")

overall = pd.DataFrame([
    {
        "Model": "Ridge Biasa",
        **evaluate(
            result["actual_orders"],
            result["ridge_prediction"]
        )
    },
    {
        "Model": "Weighted Ridge",
        **evaluate(
            result["actual_orders"],
            result["weighted_prediction"]
        )
    }
])

print(overall.to_string(index=False))


# =====================================================
# 9. EVALUASI PER FOLD
# =====================================================

print("\n========== HASIL PER FOLD ==========")

for fold, group in result.groupby("fold"):

    print(f"\nFold {fold}")

    comparison = pd.DataFrame([
        {
            "Model": "Ridge Biasa",
            **evaluate(
                group["actual_orders"],
                group["ridge_prediction"]
            )
        },
        {
            "Model": "Weighted Ridge",
            **evaluate(
                group["actual_orders"],
                group["weighted_prediction"]
            )
        }
    ])

    print(comparison.to_string(index=False))


# =====================================================
# 10. EVALUASI PER KATEGORI
# =====================================================

print("\n========== HASIL PER KATEGORI ==========")

for category, group in result.groupby("category"):

    print(f"\n{category}")

    comparison = pd.DataFrame([
        {
            "Model": "Ridge Biasa",
            **evaluate(
                group["actual_orders"],
                group["ridge_prediction"]
            )
        },
        {
            "Model": "Weighted Ridge",
            **evaluate(
                group["actual_orders"],
                group["weighted_prediction"]
            )
        }
    ])

    print(comparison.to_string(index=False))


# =====================================================
# 11. MENYIMPAN HASIL
# =====================================================

result.to_csv(OUTPUT_PATH, index=False)

print("\n========== VALIDASI SELESAI ==========")
print("Jumlah prediksi:", len(result))
print("File hasil:", OUTPUT_PATH)
