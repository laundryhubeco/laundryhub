
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.base import clone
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

outer_cv = TimeSeriesSplit(
    n_splits=4,
    test_size=30
)

inner_cv = TimeSeriesSplit(
    n_splits=3,
    test_size=20
)


# =====================================================
# 6. KONFIGURASI MODEL
# =====================================================

def buat_models():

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
# 8. WALK-FORWARD DENGAN OOF BIAS
# =====================================================

hasil_fold = []
seluruh_prediksi = []

print("========== INFORMASI DATA ==========")
print("Jumlah data:", len(data))
print("Periode:", data["date"].min(), "sampai", data["date"].max())

for fold, (train_idx, test_idx) in enumerate(
    outer_cv.split(X), start=1
):

    print(f"\n========== FOLD {fold} ==========")

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    tanggal_test = data["date"].iloc[test_idx]

    print("Jumlah training:", len(train_idx))
    print("Jumlah testing:", len(test_idx))
    print("Awal testing:", tanggal_test.iloc[0].date())
    print("Akhir testing:", tanggal_test.iloc[-1].date())

    for nama, model_template in buat_models().items():

        # -----------------------------------------
        # A. MENGHITUNG BIAS DENGAN INNER
        # WALK-FORWARD / OUT-OF-FOLD
        # -----------------------------------------

        residual_oof = []

        for inner_train_idx, inner_val_idx in inner_cv.split(
            X_train
        ):

            model_inner = clone(model_template)

            X_inner_train = X_train.iloc[inner_train_idx]
            y_inner_train = y_train.iloc[inner_train_idx]

            X_inner_val = X_train.iloc[inner_val_idx]
            y_inner_val = y_train.iloc[inner_val_idx]

            model_inner.fit(
                X_inner_train,
                y_inner_train
            )

            pred_inner = model_inner.predict(X_inner_val)

            residual = (
                y_inner_val.to_numpy() - pred_inner
            )

            residual_oof.extend(residual)

        bias = float(np.mean(residual_oof))

        # -----------------------------------------
        # B. LATIH MODEL FINAL DENGAN SELURUH
        # DATA TRAINING OUTER FOLD
        # -----------------------------------------

        model_final = clone(model_template)

        model_final.fit(X_train, y_train)

        pred_raw = model_final.predict(X_test)

        pred_corrected = pred_raw + bias

        # -----------------------------------------
        # C. EVALUASI
        # -----------------------------------------

        for metode, prediksi in [
            ("Tanpa_Koreksi", pred_raw),
            ("OOF_Bias_Correction", pred_corrected)
        ]:

            metrik = evaluasi(
                y_test,
                prediksi
            )

            hasil_fold.append({
                "Fold": fold,
                "Model": nama,
                "Metode": metode,
                "Bias_OOF": round(bias, 3),
                "Jumlah_Data_OOF": len(residual_oof),
                **metrik
            })

            for i in range(len(test_idx)):

                seluruh_prediksi.append({
                    "Fold": fold,
                    "date": tanggal_test.iloc[i],
                    "aktual": y_test.iloc[i],
                    "Model": nama,
                    "Metode": metode,
                    "prediksi": prediksi[i]
                })

            print(
                f"{nama} | {metode} | "
                f"MAE: {metrik['MAE']} | "
                f"RMSE: {metrik['RMSE']} | "
                f"R2: {metrik['R2']} | "
                f"Bias OOF: {bias:.3f}"
            )


# =====================================================
# 9. BASELINE SEASONAL NAIVE
# =====================================================

print("\n========== BASELINE SEASONAL NAIVE ==========")

for fold, (_, test_idx) in enumerate(
    outer_cv.split(X), start=1
):

    aktual = y.iloc[test_idx].to_numpy()

    prediksi = (
        data["lag_7"].iloc[test_idx].to_numpy()
    )

    metrik = evaluasi(aktual, prediksi)

    hasil_fold.append({
        "Fold": fold,
        "Model": "Seasonal_Naive",
        "Metode": "Lag_7",
        "Bias_OOF": 0,
        "Jumlah_Data_OOF": 0,
        **metrik
    })

    for i, idx in enumerate(test_idx):

        seluruh_prediksi.append({
            "Fold": fold,
            "date": data["date"].iloc[idx],
            "aktual": aktual[i],
            "Model": "Seasonal_Naive",
            "Metode": "Lag_7",
            "prediksi": prediksi[i]
        })

    print(
        f"Fold {fold} | "
        f"MAE: {metrik['MAE']} | "
        f"RMSE: {metrik['RMSE']} | "
        f"R2: {metrik['R2']}"
    )


# =====================================================
# 10. RINGKASAN HASIL SETIAP FOLD
# =====================================================

df_fold = pd.DataFrame(hasil_fold)

print("\n========== HASIL SETIAP FOLD ==========")
print(df_fold.to_string(index=False))


# =====================================================
# 11. HASIL AGREGAT
# =====================================================

df_prediksi = pd.DataFrame(seluruh_prediksi)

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

print("\n========== HASIL AGREGAT ==========")
print(df_agregat.to_string(index=False))


# =====================================================
# 12. MENYIMPAN HASIL
# =====================================================

df_fold.to_csv(
    RESULT_DIR / "hasil_oof_bias_per_fold.csv",
    index=False
)

df_agregat.to_csv(
    RESULT_DIR / "hasil_oof_bias_agregat.csv",
    index=False
)

df_prediksi.to_csv(
    RESULT_DIR / "prediksi_oof_bias.csv",
    index=False
)


print("\n========== PROSES SELESAI ==========")
print("Hasil berhasil disimpan di:")
print(RESULT_DIR)