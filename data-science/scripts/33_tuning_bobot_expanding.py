
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "dataset" / "daily_orders_real_supabase.csv"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "total_orders"
ALPHA = 10
THRESHOLD = 20

BOBOT_EKSPERIMEN = [1.0, 1.5, 2.0, 3.0]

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


# ============================================================
# 2. MEMBACA DATA
# ============================================================

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

print("=" * 60)
print("TUNING WEIGHTED RIDGE - EXPANDING WINDOW")
print("=" * 60)

print("Jumlah data:", len(df))
print("Periode:", df["date"].min(), "sampai", df["date"].max())


# ============================================================
# 3. FEATURE ENGINEERING
# Sama dengan script 29
# ============================================================

df["trend"] = np.arange(len(df))

df["lag_1"] = df[TARGET].shift(1)
df["lag_7"] = df[TARGET].shift(7)
df["lag_14"] = df[TARGET].shift(14)

df["rolling_mean_7"] = (
    df[TARGET].shift(1).rolling(7).mean()
)

df["rolling_mean_14"] = (
    df[TARGET].shift(1).rolling(14).mean()
)

df["rolling_std_7"] = (
    df[TARGET].shift(1).rolling(7).std()
)

df["rolling_max_7"] = (
    df[TARGET].shift(1).rolling(7).max()
)

data = df.dropna(
    subset=FEATURES + [TARGET]
).copy()

data = data.reset_index(drop=True)

X = data[FEATURES]
y = data[TARGET]

print("\nData setelah feature engineering:", len(data))
print("Jumlah fitur:", len(FEATURES))


# ============================================================
# 4. TIME SERIES SPLIT
# ============================================================

splitter = TimeSeriesSplit(
    n_splits=4,
    test_size=30
)

print("\nJumlah fold: 4")
print("Pengujian setiap fold: 30 hari")
print("Metode: Expanding-window, fit ulang setiap hari")


# ============================================================
# 5. MODEL
# ============================================================

def buat_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=ALPHA))
    ])


# ============================================================
# 6. WALK-FORWARD EXPANDING-WINDOW
# ============================================================

hasil = []

for fold, (_, test_idx) in enumerate(
    splitter.split(data), start=1
):

    print(f"\n========== FOLD {fold} ==========")

    for idx in test_idx:

        # Training selalu menggunakan data sebelum
        # tanggal yang sedang diprediksi.
        train_data = data.iloc[:idx]

        X_train = train_data[FEATURES]
        y_train = train_data[TARGET]

        X_test = data.iloc[[idx]][FEATURES]

        aktual = int(data.loc[idx, TARGET])
        tanggal = data.loc[idx, "date"]

        # Setiap bobot dilatih ulang pada tanggal yang sama.
        for bobot in BOBOT_EKSPERIMEN:

            model = buat_model()

            weights = np.where(
                y_train >= THRESHOLD,
                bobot,
                1.0
            )

            model.fit(
                X_train,
                y_train,
                ridge__sample_weight=weights
            )

            pred_raw = float(model.predict(X_test)[0])

            pred_final = max(
                0,
                int(np.rint(pred_raw))
            )

            error = aktual - pred_final

            kategori = (
                "Pesanan Tinggi"
                if aktual >= THRESHOLD
                else "Pesanan Normal"
            )

            hasil.append({
                "fold": fold,
                "date": tanggal,
                "actual_orders": aktual,
                "weight_high": bobot,
                "prediction_raw": pred_raw,
                "predicted_orders": pred_final,
                "error": error,
                "abs_error": abs(error),
                "category": kategori,
                "training_rows": len(train_data)
            })

    print("Fold selesai.")


# ============================================================
# 7. MENYIMPAN DETAIL PREDIKSI
# ============================================================

df_hasil = pd.DataFrame(hasil)

df_hasil.to_csv(
    RESULT_DIR / "hasil_tuning_bobot_expanding.csv",
    index=False
)


# ============================================================
# 8. FUNGSI EVALUASI
# ============================================================

def evaluasi(data):

    actual = data["actual_orders"]
    predicted = data["predicted_orders"]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mask = actual != 0

    if mask.any():
        mape = (
            np.abs(
                (actual[mask] - predicted[mask])
                / actual[mask]
            ).mean() * 100
        )
    else:
        mape = np.nan

    bias = (predicted - actual).mean()

    underprediction = (
        (predicted < actual).mean() * 100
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
# 9. EVALUASI KESELURUHAN
# ============================================================

print("\n========== EVALUASI KESELURUHAN ==========")

ringkasan = []

for bobot in BOBOT_EKSPERIMEN:

    subset = df_hasil[
        df_hasil["weight_high"] == bobot
    ]

    ringkasan.append({
        "Bobot": bobot,
        **evaluasi(subset)
    })

df_ringkasan = pd.DataFrame(ringkasan)

print(df_ringkasan.round(3).to_string(index=False))

df_ringkasan.to_csv(
    RESULT_DIR / "ringkasan_tuning_bobot_expanding.csv",
    index=False
)


# ============================================================
# 10. EVALUASI PER KATEGORI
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

        hasil_kategori.append({
            "Bobot": bobot,
            "Kategori": kategori,
            **evaluasi(subset)
        })

df_kategori = pd.DataFrame(hasil_kategori)

print(df_kategori.round(3).to_string(index=False))

df_kategori.to_csv(
    RESULT_DIR / "ringkasan_tuning_bobot_expanding_kategori.csv",
    index=False
)


# ============================================================
# 11. EVALUASI PER FOLD
# ============================================================

print("\n========== EVALUASI PER FOLD ==========")

hasil_fold = []

for bobot in BOBOT_EKSPERIMEN:

    for fold in sorted(df_hasil["fold"].unique()):

        subset = df_hasil[
            (df_hasil["weight_high"] == bobot)
            & (df_hasil["fold"] == fold)
        ]

        hasil_fold.append({
            "Bobot": bobot,
            "Fold": fold,
            **evaluasi(subset)
        })

df_fold = pd.DataFrame(hasil_fold)

print(df_fold.round(3).to_string(index=False))

df_fold.to_csv(
    RESULT_DIR / "ringkasan_tuning_bobot_expanding_fold.csv",
    index=False
)


# ============================================================
# 12. SELESAI
# ============================================================

print("\n========== FILE BERHASIL DISIMPAN ==========")
print("hasil_tuning_bobot_expanding.csv")
print("ringkasan_tuning_bobot_expanding.csv")
print("ringkasan_tuning_bobot_expanding_kategori.csv")
print("ringkasan_tuning_bobot_expanding_fold.csv")

print("\n========== TUNING SELESAI ==========")
