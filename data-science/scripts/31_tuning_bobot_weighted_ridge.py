
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(exist_ok=True)

DATA_PATH = DATASET_DIR / "daily_orders_real_supabase.csv"

TARGET = "total_orders"

FEATURES = [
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

BOBOT_EKSPERIMEN = [1.0, 1.5, 2.0, 3.0]

BATAS_PESANAN_TINGGI = 20


# ============================================================
# 1. MEMUAT DATA
# ============================================================

print("=" * 60)
print("TUNING BOBOT WEIGHTED RIDGE")
print("=" * 60)

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

print("\nJumlah data:", len(df))
print("Periode:", df["date"].min(), "sampai", df["date"].max())


# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================

y = df[TARGET]

df["trend"] = np.arange(len(df))

# Menggunakan data hari sebelumnya agar tidak terjadi leakage
y_shift = y.shift(1)

df["lag_1"] = y.shift(1)
df["lag_7"] = y.shift(7)

df["rolling_mean_7"] = y_shift.rolling(7).mean()

df["lag_14"] = y.shift(14)
df["rolling_mean_14"] = y_shift.rolling(14).mean()

df["rolling_std_7"] = y_shift.rolling(7).std()
df["rolling_max_7"] = y_shift.rolling(7).max()

df_model = df.dropna(
    subset=FEATURES + [TARGET]
).reset_index(drop=True)

X = df_model[FEATURES]
y = df_model[TARGET]
dates = df_model["date"]

print("\nJumlah data setelah feature engineering:", len(df_model))
print("Jumlah fitur:", len(FEATURES))


# ============================================================
# 3. VALIDASI TIME SERIES
# ============================================================

tscv = TimeSeriesSplit(
    n_splits=4,
    test_size=30
)

print("\nJumlah fold: 4")
print("Pengujian setiap fold: 30 hari")


# ============================================================
# 4. MODEL RIDGE
# ============================================================

def buat_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10))
    ])


# ============================================================
# 5. EKSPERIMEN TUNING BOBOT
# ============================================================

hasil = []

for fold, (train_idx, test_idx) in enumerate(
    tscv.split(X), start=1
):

    print(f"\n========== FOLD {fold} ==========")

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    date_test = dates.iloc[test_idx]

    for bobot_tinggi in BOBOT_EKSPERIMEN:

        model = buat_model()

        # Bobot 1 untuk pesanan normal.
        # Bobot eksperimen untuk pesanan tinggi.
        sample_weights = np.where(
            y_train >= BATAS_PESANAN_TINGGI,
            bobot_tinggi,
            1.0
        )

        model.fit(
            X_train,
            y_train,
            ridge__sample_weight=sample_weights
        )

        prediksi_raw = model.predict(X_test)

        prediksi = np.maximum(
            0,
            np.rint(prediksi_raw)
        ).astype(int)

        for i in range(len(test_idx)):

            aktual = int(y_test.iloc[i])
            prediksi_i = int(prediksi[i])

            # Error positif = prediksi terlalu rendah
            # Error negatif = prediksi terlalu tinggi
            error = aktual - prediksi_i

            kategori = (
                "Pesanan Tinggi"
                if aktual >= BATAS_PESANAN_TINGGI
                else "Pesanan Normal"
            )

            hasil.append({
                "fold": fold,
                "date": date_test.iloc[i],
                "actual_orders": aktual,
                "weight_high": bobot_tinggi,
                "prediction_raw": prediksi_raw[i],
                "predicted_orders": prediksi_i,
                "error": error,
                "abs_error": abs(error),
                "category": kategori,
                "training_rows": len(train_idx)
            })

    print("Fold selesai.")


# ============================================================
# 6. MENYIMPAN DETAIL PREDIKSI
# ============================================================

df_hasil = pd.DataFrame(hasil)

detail_path = RESULT_DIR / "hasil_tuning_bobot.csv"

df_hasil.to_csv(detail_path, index=False)


# ============================================================
# 7. FUNGSI EVALUASI
# ============================================================

def evaluasi(data):

    aktual = data["actual_orders"]
    prediksi = data["predicted_orders"]

    mae = mean_absolute_error(aktual, prediksi)

    rmse = np.sqrt(
        mean_squared_error(aktual, prediksi)
    )

    data_nonzero = aktual != 0

    if data_nonzero.sum() > 0:
        mape = (
            np.abs(
                (aktual[data_nonzero] - prediksi[data_nonzero])
                / aktual[data_nonzero]
            ).mean() * 100
        )
    else:
        mape = np.nan

    bias = (prediksi - aktual).mean()

    underprediction = (
        (prediksi < aktual).mean() * 100
    )

    return {
        "Jumlah_Prediksi": len(data),
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_pct": mape,
        "Bias": bias,
        "Underprediction_pct": underprediction
    }


# ============================================================
# 8. EVALUASI KESELURUHAN
# ============================================================

print("\n========== EVALUASI KESELURUHAN ==========")

ringkasan = []

for bobot in BOBOT_EKSPERIMEN:

    subset = df_hasil[
        df_hasil["weight_high"] == bobot
    ]

    metrik = evaluasi(subset)

    ringkasan.append({
        "Bobot_Pesanan_Tinggi": bobot,
        **metrik
    })

df_ringkasan = pd.DataFrame(ringkasan)

print(
    df_ringkasan.round(3).to_string(index=False)
)


# ============================================================
# 9. EVALUASI PER KATEGORI
# ============================================================

print("\n========== EVALUASI PER KATEGORI ==========")

hasil_kategori = []

for bobot in BOBOT_EKSPERIMEN:

    subset_bobot = df_hasil[
        df_hasil["weight_high"] == bobot
    ]

    for kategori in [
        "Pesanan Normal",
        "Pesanan Tinggi"
    ]:

        subset = subset_bobot[
            subset_bobot["category"] == kategori
        ]

        if len(subset) == 0:
            continue

        metrik = evaluasi(subset)

        hasil_kategori.append({
            "Bobot_Pesanan_Tinggi": bobot,
            "Kategori": kategori,
            **metrik
        })

df_kategori = pd.DataFrame(hasil_kategori)

print(
    df_kategori.round(3).to_string(index=False)
)


# ============================================================
# 10. SIMPAN HASIL
# ============================================================

ringkasan_path = (
    RESULT_DIR / "ringkasan_tuning_bobot.csv"
)

kategori_path = (
    RESULT_DIR / "ringkasan_tuning_bobot_kategori.csv"
)

df_ringkasan.to_csv(ringkasan_path, index=False)
df_kategori.to_csv(kategori_path, index=False)

print("\n========== FILE BERHASIL DISIMPAN ==========")
print(detail_path)
print(ringkasan_path)
print(kategori_path)

print("\n========== TUNING SELESAI ==========")
