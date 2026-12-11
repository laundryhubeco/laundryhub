
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =====================================================
# 1. PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders.csv"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. MEMBACA DATA
# =====================================================

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])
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
data = data.reset_index(drop=True)

X = data[features]
y = data["total_orders"]


# =====================================================
# 5. KONFIGURASI WALK-FORWARD
# =====================================================

n_splits = 4
test_size = 30

tscv = TimeSeriesSplit(
    n_splits=n_splits,
    test_size=test_size
)

print("========== INFORMASI DATA ==========")
print("Jumlah data:", len(data))
print("Periode:", data["date"].min(), "sampai", data["date"].max())
print("Jumlah fold:", n_splits)
print("Ukuran testing setiap fold:", test_size)


# =====================================================
# 6. KONFIGURASI MODEL
# =====================================================

def buat_model():

    return {
        "Random_Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=2,
            random_state=42
        ),

        "Ridge_Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=10))
        ])
    }


# =====================================================
# 7. FUNGSI EVALUASI
# =====================================================

def evaluasi(y_actual, y_pred):

    return {
        "MAE": round(
            mean_absolute_error(y_actual, y_pred), 3
        ),
        "RMSE": round(
            np.sqrt(mean_squared_error(y_actual, y_pred)), 3
        ),
        "R2": round(
            r2_score(y_actual, y_pred), 3
        )
    }


# =====================================================
# 8. WALK-FORWARD VALIDATION
# =====================================================

hasil_fold = []
seluruh_prediksi = []

for fold, (train_idx, test_idx) in enumerate(
    tscv.split(X), start=1
):

    print(f"\n========== FOLD {fold} ==========")

    X_train_fold = X.iloc[train_idx]
    y_train_fold = y.iloc[train_idx]

    X_test_fold = X.iloc[test_idx]
    y_test_fold = y.iloc[test_idx]

    tanggal_test = data["date"].iloc[test_idx]

    # Ambil 20% terakhir dari training
    # sebagai data kalibrasi bias.
    calibration_size = max(
        1, int(len(train_idx) * 0.2)
    )

    core_size = len(train_idx) - calibration_size

    X_core = X_train_fold.iloc[:core_size]
    y_core = y_train_fold.iloc[:core_size]

    X_calibration = X_train_fold.iloc[core_size:]
    y_calibration = y_train_fold.iloc[core_size:]

    print("Jumlah data training:", len(train_idx))
    print("Jumlah data kalibrasi:", calibration_size)
    print("Jumlah data testing:", len(test_idx))
    print("Awal testing:", tanggal_test.iloc[0].date())
    print("Akhir testing:", tanggal_test.iloc[-1].date())

    models = buat_model()

    for nama, model in models.items():

        # -----------------------------
        # A. MENGHITUNG BIAS KALIBRASI
        # -----------------------------

        model.fit(X_core, y_core)

        pred_calibration = model.predict(X_calibration)

        bias = np.mean(
            y_calibration.to_numpy() - pred_calibration
        )

        # -----------------------------
        # B. REFIT DENGAN SELURUH TRAINING
        # -----------------------------

        model.fit(X_train_fold, y_train_fold)

        pred_raw = model.predict(X_test_fold)

        pred_corrected = pred_raw + bias

        # -----------------------------
        # C. EVALUASI
        # -----------------------------

        for metode, prediksi in [
            ("Tanpa_Koreksi", pred_raw),
            ("Bias_Correction", pred_corrected)
        ]:

            metrik = evaluasi(
                y_test_fold,
                prediksi
            )

            hasil_fold.append({
                "Fold": fold,
                "Model": nama,
                "Metode": metode,
                "Bias_Kalibrasi": round(bias, 3),
                **metrik
            })

            for i in range(len(test_idx)):

                seluruh_prediksi.append({
                    "Fold": fold,
                    "date": tanggal_test.iloc[i],
                    "aktual": y_test_fold.iloc[i],
                    "Model": nama,
                    "Metode": metode,
                    "prediksi": prediksi[i]
                })

            print(
                f"{nama} | {metode} | "
                f"MAE: {metrik['MAE']} | "
                f"RMSE: {metrik['RMSE']} | "
                f"R2: {metrik['R2']}"
            )


# =====================================================
# 9. BASELINE SEASONAL NAIVE
# =====================================================

prediksi_naive = []

for fold, (_, test_idx) in enumerate(
    tscv.split(X), start=1
):

    aktual = y.iloc[test_idx].to_numpy()
    prediksi = data["lag_7"].iloc[test_idx].to_numpy()

    metrik = evaluasi(aktual, prediksi)

    hasil_fold.append({
        "Fold": fold,
        "Model": "Seasonal_Naive",
        "Metode": "Lag_7",
        "Bias_Kalibrasi": 0,
        **metrik
    })

    for i, idx in enumerate(test_idx):

        prediksi_naive.append({
            "Fold": fold,
            "date": data["date"].iloc[idx],
            "aktual": aktual[i],
            "Model": "Seasonal_Naive",
            "Metode": "Lag_7",
            "prediksi": prediksi[i]
        })


# =====================================================
# 10. RINGKASAN HASIL PER FOLD
# =====================================================

df_fold = pd.DataFrame(hasil_fold)

print("\n========== HASIL SETIAP FOLD ==========")
print(df_fold.to_string(index=False))


# =====================================================
# 11. RINGKASAN KESELURUHAN
# =====================================================

df_prediksi = pd.DataFrame(
    seluruh_prediksi + prediksi_naive
)

hasil_agregat = []

for (nama, metode), subset in df_prediksi.groupby(
    ["Model", "Metode"]
):

    metrik = evaluasi(
        subset["aktual"],
        subset["prediksi"]
    )

    hasil_agregat.append({
        "Model": nama,
        "Metode": metode,
        "Jumlah_Prediksi": len(subset),
        **metrik
    })

df_agregat = pd.DataFrame(hasil_agregat)

df_agregat = df_agregat.sort_values(
    "MAE"
).reset_index(drop=True)

print("\n========== HASIL AGREGAT WALK-FORWARD ==========")
print(df_agregat.to_string(index=False))


# =====================================================
# 12. MENYIMPAN HASIL
# =====================================================

df_fold.to_csv(
    RESULT_DIR / "hasil_walk_forward_per_fold.csv",
    index=False
)

df_agregat.to_csv(
    RESULT_DIR / "hasil_walk_forward_agregat.csv",
    index=False
)

df_prediksi.to_csv(
    RESULT_DIR / "prediksi_walk_forward.csv",
    index=False
)

print("\n========== PROSES SELESAI ==========")
print("Hasil tersimpan di:", RESULT_DIR)