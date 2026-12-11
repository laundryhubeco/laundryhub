
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


# =====================================================
# 1. KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders_real_supabase.csv"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 10
HIGH_DEMAND_THRESHOLD = 20

WEIGHTS = [1.0, 1.5, 2.0, 3.0]

OUTER_SPLITS = 3
OUTER_TEST_SIZE = 30

INNER_SPLITS = 2
INNER_TEST_SIZE = 30


# =====================================================
# 2. MEMBACA DATA
# =====================================================

df = pd.read_csv(DATA_PATH, parse_dates=["date"])

df = df.sort_values("date").reset_index(drop=True)

print("=" * 65)
print("NESTED WALK-FORWARD VALIDATION")
print("=" * 65)

print("Jumlah data:", len(df))
print("Periode:", df["date"].min(), "sampai", df["date"].max())


# =====================================================
# 3. FEATURE ENGINEERING
# =====================================================

y_original = df["total_orders"].copy()

df["trend"] = np.arange(len(df))

y_shift = y_original.shift(1)

df["lag_1"] = y_original.shift(1)
df["lag_7"] = y_original.shift(7)
df["lag_14"] = y_original.shift(14)

df["rolling_mean_7"] = y_shift.rolling(7).mean()
df["rolling_mean_14"] = y_shift.rolling(14).mean()

df["rolling_std_7"] = y_shift.rolling(7).std()
df["rolling_max_7"] = y_shift.rolling(7).max()


# =====================================================
# 4. MENENTUKAN FITUR
# =====================================================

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

data = df.dropna(
    subset=FEATURES + ["total_orders"]
).reset_index(drop=True)

X = data[FEATURES]
y = data["total_orders"].astype(float)
dates = data["date"]

print("\nJumlah data setelah feature engineering:", len(data))
print("Jumlah fitur:", len(FEATURES))


# =====================================================
# 5. FUNGSI MODEL
# =====================================================

def buat_model():

    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=ALPHA))
    ])


def latih_prediksi(train_data, test_row, bobot):

    X_train = train_data[FEATURES]
    y_train = train_data["total_orders"]

    X_test = test_row[FEATURES]

    sample_weights = np.where(
        y_train >= HIGH_DEMAND_THRESHOLD,
        bobot,
        1.0
    )

    model = buat_model()

    model.fit(
        X_train,
        y_train,
        ridge__sample_weight=sample_weights
    )

    pred_raw = float(model.predict(X_test)[0])

    pred_final = max(
        0,
        int(np.rint(pred_raw))
    )

    return pred_raw, pred_final


# =====================================================
# 6. FUNGSI EVALUASI
# =====================================================

def evaluasi(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mask = actual != 0

    if mask.any():

        mape = np.mean(
            np.abs(
                (actual[mask] - predicted[mask])
                / actual[mask]
            )
        ) * 100

    else:
        mape = np.nan

    bias = np.mean(predicted - actual)

    underprediction = np.mean(
        predicted < actual
    ) * 100

    return {
        "Jumlah_Prediksi": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_pct": mape,
        "Bias": bias,
        "Underprediction_pct": underprediction
    }


# =====================================================
# 7. OUTER WALK-FORWARD VALIDATION
# =====================================================

outer_splitter = TimeSeriesSplit(
    n_splits=OUTER_SPLITS,
    test_size=OUTER_TEST_SIZE
)

seluruh_hasil = []
hasil_pemilihan_bobot = []

print("\n" + "=" * 65)
print("MEMULAI OUTER VALIDATION")
print("=" * 65)


for outer_fold, (outer_train_idx, outer_test_idx) in enumerate(
    outer_splitter.split(data),
    start=1
):

    print(f"\n========== OUTER FOLD {outer_fold} ==========")

    outer_train = data.iloc[outer_train_idx].copy()

    outer_test = data.iloc[outer_test_idx].copy()

    print("Data training:", len(outer_train))
    print("Data testing:", len(outer_test))

    print(
        "Periode testing:",
        outer_test["date"].min(),
        "sampai",
        outer_test["date"].max()
    )


    # =================================================
    # 8. INNER VALIDATION UNTUK MEMILIH BOBOT
    # =================================================

    inner_splitter = TimeSeriesSplit(
        n_splits=INNER_SPLITS,
        test_size=INNER_TEST_SIZE
    )

    hasil_inner = []

    for inner_fold, (_, inner_test_idx) in enumerate(
        inner_splitter.split(outer_train),
        start=1
    ):

        for bobot in WEIGHTS:

            actual_inner = []
            predicted_inner = []

            for idx in inner_test_idx:

                # Expanding window:
                # hanya menggunakan data sebelum tanggal prediksi

                train_inner = data.iloc[:idx]

                test_inner = data.iloc[[idx]]

                pred_raw, pred_final = latih_prediksi(
                    train_inner,
                    test_inner,
                    bobot
                )

                actual_inner.append(
                    int(test_inner["total_orders"].iloc[0])
                )

                predicted_inner.append(pred_final)

            metrik = evaluasi(
                actual_inner,
                predicted_inner
            )

            hasil_inner.append({
                "outer_fold": outer_fold,
                "inner_fold": inner_fold,
                "weight_high": bobot,
                **metrik
            })

    inner_summary = pd.DataFrame(hasil_inner)

    # Pemilihan bobot berdasarkan rata-rata MAE
    # dari seluruh inner validation.

    tuning_summary = (
        inner_summary
        .groupby("weight_high")
        .agg(
            MAE=("MAE", "mean"),
            RMSE=("RMSE", "mean"),
            MAPE_pct=("MAPE_pct", "mean")
        )
        .reset_index()
    )

    tuning_summary = tuning_summary.sort_values(
        ["MAE", "RMSE", "weight_high"]
    ).reset_index(drop=True)

    selected_weight = float(
        tuning_summary.iloc[0]["weight_high"]
    )

    print("\nHasil pemilihan bobot:")
    print(tuning_summary.round(3).to_string(index=False))

    print("\nBobot terpilih:", selected_weight)

    hasil_pemilihan_bobot.append({
        "outer_fold": outer_fold,
        "selected_weight": selected_weight,
        "inner_MAE": tuning_summary.iloc[0]["MAE"],
        "inner_RMSE": tuning_summary.iloc[0]["RMSE"]
    })


    # =================================================
    # 9. OUTER TESTING
    # =================================================

    for idx in outer_test_idx:

        train_data = data.iloc[:idx]

        test_row = data.iloc[[idx]]

        actual = int(test_row["total_orders"].iloc[0])

        tanggal = test_row["date"].iloc[0]

        # Baseline Ridge: bobot 1.0
        raw_baseline, pred_baseline = latih_prediksi(
            train_data,
            test_row,
            1.0
        )

        seluruh_hasil.append({
            "outer_fold": outer_fold,
            "date": tanggal,
            "actual_orders": actual,
            "model": "Ridge_Baseline",
            "weight_high": 1.0,
            "prediction_raw": raw_baseline,
            "predicted_orders": pred_baseline,
            "training_rows": len(train_data)
        })

        # Model dengan bobot yang dipilih dari inner validation
        raw_tuned, pred_tuned = latih_prediksi(
            train_data,
            test_row,
            selected_weight
        )

        seluruh_hasil.append({
            "outer_fold": outer_fold,
            "date": tanggal,
            "actual_orders": actual,
            "model": "Weighted_Ridge_Nested",
            "weight_high": selected_weight,
            "prediction_raw": raw_tuned,
            "predicted_orders": pred_tuned,
            "training_rows": len(train_data)
        })

    print("Outer fold selesai.")


# =====================================================
# 10. MENYIAPKAN HASIL
# =====================================================

result = pd.DataFrame(seluruh_hasil)

result["error"] = (
    result["actual_orders"] - result["predicted_orders"]
)

result["abs_error"] = result["error"].abs()

result["category"] = np.where(
    result["actual_orders"] >= HIGH_DEMAND_THRESHOLD,
    "Pesanan Tinggi",
    "Pesanan Normal"
)

selection_df = pd.DataFrame(
    hasil_pemilihan_bobot
)


# =====================================================
# 11. EVALUASI KESELURUHAN
# =====================================================

print("\n" + "=" * 65)
print("EVALUASI OUTER VALIDATION")
print("=" * 65)

summary = []

for nama, group in result.groupby("model"):

    metrik = evaluasi(
        group["actual_orders"],
        group["predicted_orders"]
    )

    summary.append({
        "Model": nama,
        **metrik
    })

summary_df = pd.DataFrame(summary)

print("\n========== KESELURUHAN ==========")
print(summary_df.round(3).to_string(index=False))


# =====================================================
# 12. EVALUASI PER FOLD
# =====================================================

fold_summary = []

print("\n========== PER FOLD ==========")

for (fold, nama), group in result.groupby(
    ["outer_fold", "model"]
):

    metrik = evaluasi(
        group["actual_orders"],
        group["predicted_orders"]
    )

    fold_summary.append({
        "outer_fold": fold,
        "Model": nama,
        **metrik
    })

fold_summary_df = pd.DataFrame(fold_summary)

print(
    fold_summary_df.round(3).to_string(index=False)
)


# =====================================================
# 13. EVALUASI PER KATEGORI
# =====================================================

category_summary = []

print("\n========== PER KATEGORI ==========")

for (nama, kategori), group in result.groupby(
    ["model", "category"]
):

    metrik = evaluasi(
        group["actual_orders"],
        group["predicted_orders"]
    )

    category_summary.append({
        "Model": nama,
        "Kategori": kategori,
        **metrik
    })

category_summary_df = pd.DataFrame(
    category_summary
)

print(
    category_summary_df.round(3).to_string(index=False)
)


# =====================================================
# 14. MENYIMPAN HASIL
# =====================================================

result.to_csv(
    RESULT_DIR / "hasil_nested_walk_forward.csv",
    index=False
)

summary_df.to_csv(
    RESULT_DIR / "ringkasan_nested_walk_forward.csv",
    index=False
)

fold_summary_df.to_csv(
    RESULT_DIR / "evaluasi_nested_per_fold.csv",
    index=False
)

category_summary_df.to_csv(
    RESULT_DIR / "evaluasi_nested_per_kategori.csv",
    index=False
)

selection_df.to_csv(
    RESULT_DIR / "pemilihan_bobot_nested.csv",
    index=False
)


# =====================================================
# 15. KESIMPULAN AWAL
# =====================================================

print("\n" + "=" * 65)
print("PEMILIHAN BOBOT PER OUTER FOLD")
print("=" * 65)

print(selection_df.to_string(index=False))

print("\n========== FILE BERHASIL DISIMPAN ==========")

print("hasil_nested_walk_forward.csv")
print("ringkasan_nested_walk_forward.csv")
print("evaluasi_nested_per_fold.csv")
print("evaluasi_nested_per_kategori.csv")
print("pemilihan_bobot_nested.csv")

print("\n========== NESTED VALIDATION SELESAI ==========")
