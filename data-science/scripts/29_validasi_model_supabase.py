
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =====================================================
# 1. PATH DAN KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "dataset" / "daily_orders_real_supabase.csv"
)

RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = RESULT_DIR / "hasil_validasi_model_supabase.csv"
SUMMARY_PATH = RESULT_DIR / "ringkasan_model_supabase.csv"

N_SPLITS = 4
TEST_SIZE = 30

ALPHA = 10
HIGH_DEMAND_THRESHOLD = 20
HIGH_DEMAND_WEIGHT = 2.0


# =====================================================
# 2. MEMBACA DATA
# =====================================================

df = pd.read_csv(DATA_PATH, parse_dates=["date"])

df = df.sort_values("date").reset_index(drop=True)

print("=" * 60)
print("VALIDASI MODEL ORDER FORECASTING - SUPABASE")
print("=" * 60)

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

data = df.dropna(subset=features).copy()
data = data.reset_index(drop=True)

X = data[features]
y = data["total_orders"]


# =====================================================
# 5. WALK-FORWARD CONFIGURATION
# =====================================================

splitter = TimeSeriesSplit(
    n_splits=N_SPLITS,
    test_size=TEST_SIZE
)

print("\n========== INFORMASI VALIDASI ==========")
print("Jumlah data setelah feature engineering:", len(data))
print("Jumlah fitur:", len(features))
print("Jumlah fold:", N_SPLITS)
print("Testing setiap fold:", TEST_SIZE)
print("Total target pengujian:", N_SPLITS * TEST_SIZE)


# =====================================================
# 6. FUNGSI PEMBUAT MODEL
# =====================================================

def buat_model():

    return {
        "Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=ALPHA))
        ]),

        "Weighted_Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=ALPHA))
        ]),

        "Random_Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }


# =====================================================
# 7. FUNGSI EVALUASI
# =====================================================

def evaluasi(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    bias = np.mean(predicted - actual)

    # MAPE dihitung pada nilai aktual bukan nol
    mask = np.asarray(actual) != 0

    if mask.any():
        mape = np.mean(
            np.abs(
                (np.asarray(actual)[mask] -
                 np.asarray(predicted)[mask]) /
                np.asarray(actual)[mask]
            )
        ) * 100
    else:
        mape = np.nan

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "MAPE_nonzero_pct": round(mape, 3),
        "Bias": round(bias, 3)
    }


# =====================================================
# 8. WALK-FORWARD VALIDATION
# =====================================================

seluruh_hasil = []

for fold, (_, test_idx) in enumerate(
    splitter.split(data), start=1
):

    print(f"\n========== FOLD {fold} ==========")

    print("Jumlah pengujian:", len(test_idx))

    for idx in test_idx:

        # Training hanya menggunakan data sebelum tanggal
        # yang sedang diprediksi.

        train_data = data.iloc[:idx]

        X_train = train_data[features]
        y_train = train_data["total_orders"]

        X_test = data.iloc[[idx]][features]

        actual = int(data.loc[idx, "total_orders"])
        tanggal = data.loc[idx, "date"]

        models = buat_model()

        for nama, model in models.items():

            if nama == "Weighted_Ridge":

                weights = np.where(
                    y_train >= HIGH_DEMAND_THRESHOLD,
                    HIGH_DEMAND_WEIGHT,
                    1.0
                )

                model.fit(
                    X_train,
                    y_train,
                    ridge__sample_weight=weights
                )

            else:
                model.fit(X_train, y_train)

            pred_raw = float(model.predict(X_test)[0])

            pred_final = max(
                0,
                int(np.rint(pred_raw))
            )

            seluruh_hasil.append({
                "fold": fold,
                "date": tanggal,
                "actual_orders": actual,
                "model": nama,
                "prediction_raw": pred_raw,
                "predicted_orders": pred_final,
                "error": actual - pred_final,
                "abs_error": abs(actual - pred_final),
                "training_rows": len(train_data)
            })

    print("Fold selesai.")


# =====================================================
# 9. MENYIAPKAN HASIL
# =====================================================

result = pd.DataFrame(seluruh_hasil)

result["category"] = np.where(
    result["actual_orders"] >= HIGH_DEMAND_THRESHOLD,
    "Pesanan Tinggi",
    "Pesanan Normal"
)


# =====================================================
# 10. EVALUASI KESELURUHAN
# =====================================================

print("\n========== EVALUASI KESELURUHAN ==========")

summary = []

for nama, group in result.groupby("model"):

    metrik = evaluasi(
        group["actual_orders"],
        group["predicted_orders"]
    )

    summary.append({
        "Model": nama,
        "Jumlah_Prediksi": len(group),
        **metrik
    })

summary_df = pd.DataFrame(summary)

summary_df = summary_df.sort_values(
    "MAE"
).reset_index(drop=True)

print(summary_df.to_string(index=False))


# =====================================================
# 11. EVALUASI PER FOLD
# =====================================================

print("\n========== EVALUASI PER FOLD ==========")

for fold, group in result.groupby("fold"):

    print(f"\nFold {fold}")

    for nama, subset in group.groupby("model"):

        metrik = evaluasi(
            subset["actual_orders"],
            subset["predicted_orders"]
        )

        print(nama, metrik)


# =====================================================
# 12. EVALUASI PESANAN TINGGI
# =====================================================

print("\n========== EVALUASI PER KATEGORI ==========")

for category, group in result.groupby("category"):

    print(f"\n{category}")

    for nama, subset in group.groupby("model"):

        metrik = evaluasi(
            subset["actual_orders"],
            subset["predicted_orders"]
        )

        print(nama, metrik)


# =====================================================
# 13. MENYIMPAN HASIL
# =====================================================

result.to_csv(OUTPUT_PATH, index=False)

summary_df.to_csv(SUMMARY_PATH, index=False)

print("\n========== VALIDASI SELESAI ==========")

print("Jumlah prediksi:", len(result))
print("File detail:", OUTPUT_PATH)
print("File ringkasan:", SUMMARY_PATH)
