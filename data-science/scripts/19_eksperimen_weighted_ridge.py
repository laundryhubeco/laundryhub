
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =====================================================
# 1. PATH DAN KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders.csv"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = RESULT_DIR / "hasil_weighted_ridge.csv"

ALPHA = 10
HIGH_DEMAND_THRESHOLD = 20
HIGH_DEMAND_WEIGHT = 2.0
TEST_RATIO = 0.20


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

data = df.dropna(subset=features).copy()

split_index = int(len(data) * (1 - TEST_RATIO))

test_data = data.iloc[split_index:]


# =====================================================
# 5. WALK-FORWARD EXPERIMENT
# =====================================================

hasil = []

for idx in test_data.index:

    train_data = data.loc[data.index < idx].copy()

    X_train = train_data[features]
    y_train = train_data["total_orders"]

    X_test = data.loc[[idx], features]

    # Model Ridge biasa
    model_normal = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=ALPHA))
    ])

    model_normal.fit(X_train, y_train)

    pred_normal = float(
        model_normal.predict(X_test)[0]
    )

    # Memberikan bobot lebih besar pada
    # data training dengan permintaan tinggi
    sample_weights = np.where(
        y_train >= HIGH_DEMAND_THRESHOLD,
        HIGH_DEMAND_WEIGHT,
        1.0
    )

    model_weighted = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=ALPHA))
    ])

    model_weighted.fit(
        X_train,
        y_train,
        ridge__sample_weight=sample_weights
    )

    pred_weighted = float(
        model_weighted.predict(X_test)[0]
    )

    actual = int(data.loc[idx, "total_orders"])

    hasil.append({
        "date": data.loc[idx, "date"],
        "actual_orders": actual,
        "ridge_prediction": max(0, int(np.rint(pred_normal))),
        "weighted_prediction": max(0, int(np.rint(pred_weighted))),
        "ridge_raw": pred_normal,
        "weighted_raw": pred_weighted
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
# 7. EVALUASI PER MODEL
# =====================================================

def evaluate(data, prediction_column, model_name):

    actual = data["actual_orders"]
    predicted = data[prediction_column]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    bias = (predicted - actual).mean()

    return {
        "Model": model_name,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "Bias": round(bias, 3)
    }


print("========== PERBANDINGAN KESELURUHAN ==========")

overall = pd.DataFrame([
    evaluate(result, "ridge_prediction", "Ridge Biasa"),
    evaluate(result, "weighted_prediction", "Weighted Ridge")
])

print(overall.to_string(index=False))


# =====================================================
# 8. EVALUASI BERDASARKAN KATEGORI
# =====================================================

print("\n========== EVALUASI BERDASARKAN KATEGORI ==========")

for category, group in result.groupby("category"):

    print(f"\n{category}")

    comparison = pd.DataFrame([
        evaluate(group, "ridge_prediction", "Ridge Biasa"),
        evaluate(group, "weighted_prediction", "Weighted Ridge")
    ])

    print(comparison.to_string(index=False))


# =====================================================
# 9. MENYIMPAN HASIL
# =====================================================

result.to_csv(OUTPUT_PATH, index=False)

print("\n========== EKSPERIMEN SELESAI ==========")
print("File hasil:", OUTPUT_PATH)
