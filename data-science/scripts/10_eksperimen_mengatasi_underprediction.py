
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =====================================================
# 1. KONFIGURASI PATH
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

print("========== INFORMASI DATA ==========")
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
# 4. MENENTUKAN FITUR
# =====================================================

fitur_lama = [
    "day_of_week",
    "is_weekend",
    "is_month_start",
    "month",
    "is_holiday_closed",
    "is_pre_lebaran",
    "trend",
    "lag_1",
    "lag_7",
    "rolling_mean_7"
]

fitur_baru = fitur_lama + [
    "lag_14",
    "rolling_mean_14",
    "rolling_std_7",
    "rolling_max_7"
]


# =====================================================
# 5. MENENTUKAN BATAS VALIDASI DAN TESTING
# =====================================================

# Menggunakan batas dari dataset fitur lama
# agar tanggal validasi dan testing konsisten.

data_lama = df.dropna(subset=fitur_lama).copy()

split_index = int(len(data_lama) * 0.8)
validation_index = int(split_index * 0.8)

test_start_date = data_lama.iloc[split_index]["date"]
validation_start_date = data_lama.iloc[validation_index]["date"]

# Data dengan seluruh fitur baru
data = df.dropna(subset=fitur_baru).copy()

subtrain = data[
    data["date"] < validation_start_date
].copy()

validation = data[
    (data["date"] >= validation_start_date) &
    (data["date"] < test_start_date)
].copy()

train = data[
    data["date"] < test_start_date
].copy()

test = data[
    data["date"] >= test_start_date
].copy()


print("\n========== PEMBAGIAN DATA ==========")
print("Tanggal awal validasi:", validation_start_date.date())
print("Tanggal awal testing:", test_start_date.date())

print("Subtraining:", len(subtrain))
print("Validation:", len(validation))
print("Training:", len(train))
print("Testing:", len(test))


# =====================================================
# 6. MENYIAPKAN MODEL
# =====================================================

model_rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=5,
    min_samples_leaf=2,
    random_state=42
)

model_ridge = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=10))
])

models = {
    "Random_Forest": model_rf,
    "Ridge_Regression": model_ridge
}


# =====================================================
# 7. FUNGSI EVALUASI
# =====================================================

def evaluasi(y_actual, y_pred):

    mae = mean_absolute_error(y_actual, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_actual, y_pred)
    )

    r2 = r2_score(y_actual, y_pred)

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 3)
    }


# =====================================================
# 8. VALIDASI MODEL
# =====================================================

X_subtrain = subtrain[fitur_baru]
y_subtrain = subtrain["total_orders"]

X_validation = validation[fitur_baru]
y_validation = validation["total_orders"]

hasil_validasi = []
bias_models = {}

print("\n========== HASIL VALIDASI ==========")

for nama, model in models.items():

    model.fit(X_subtrain, y_subtrain)

    pred_validation = model.predict(X_validation)

    metrik = evaluasi(
        y_validation,
        pred_validation
    )

    # Selisih aktual dengan prediksi.
    # Nilai positif berarti model cenderung underpredict.
    bias = np.mean(
        y_validation.to_numpy() - pred_validation
    )

    bias_models[nama] = bias

    hasil_validasi.append({
        "Model": nama,
        **metrik,
        "Rata_Rata_Bias": round(bias, 3)
    })

    print(
        f"{nama} | "
        f"MAE: {metrik['MAE']} | "
        f"RMSE: {metrik['RMSE']} | "
        f"R2: {metrik['R2']} | "
        f"Bias: {bias:.3f}"
    )


# =====================================================
# 9. REFIT MODEL DENGAN SELURUH DATA TRAINING
# =====================================================

X_train = train[fitur_baru]
y_train = train["total_orders"]

X_test = test[fitur_baru]
y_test = test["total_orders"]

hasil_testing = []
prediksi_testing = pd.DataFrame({
    "date": test["date"].to_numpy(),
    "aktual": y_test.to_numpy()
})

model_tersimpan = {}

print("\n========== HASIL TESTING ==========")

for nama, model in models.items():

    model.fit(X_train, y_train)

    pred_test = model.predict(X_test)

    # Prediksi tanpa koreksi
    metrik_raw = evaluasi(y_test, pred_test)

    hasil_testing.append({
        "Model": nama,
        "Metode": "Tanpa_Koreksi",
        **metrik_raw
    })

    # Prediksi dengan koreksi bias validasi
    bias = bias_models[nama]

    pred_test_corrected = pred_test + bias

    metrik_corrected = evaluasi(
        y_test,
        pred_test_corrected
    )

    hasil_testing.append({
        "Model": nama,
        "Metode": "Bias_Correction",
        **metrik_corrected
    })

    prediksi_testing[f"{nama}_raw"] = pred_test

    prediksi_testing[f"{nama}_corrected"] = (
        pred_test_corrected
    )

    model_tersimpan[nama] = {
        "model": model,
        "bias_correction": bias,
        "features": fitur_baru
    }

    print(
        f"\n{nama}"
    )

    print(
        f"Tanpa koreksi | "
        f"MAE: {metrik_raw['MAE']} | "
        f"RMSE: {metrik_raw['RMSE']} | "
        f"R2: {metrik_raw['R2']}"
    )

    print(
        f"Dengan koreksi | "
        f"MAE: {metrik_corrected['MAE']} | "
        f"RMSE: {metrik_corrected['RMSE']} | "
        f"R2: {metrik_corrected['R2']}"
    )


# =====================================================
# 10. BASELINE SEASONAL NAIVE
# =====================================================

pred_naive = test["lag_7"].to_numpy()

metrik_naive = evaluasi(y_test, pred_naive)

hasil_testing.append({
    "Model": "Seasonal_Naive",
    "Metode": "Lag_7",
    **metrik_naive
})

prediksi_testing["Seasonal_Naive"] = pred_naive

print("\n========== BASELINE SEASONAL NAIVE ==========")

print(
    f"MAE: {metrik_naive['MAE']} | "
    f"RMSE: {metrik_naive['RMSE']} | "
    f"R2: {metrik_naive['R2']}"
)


# =====================================================
# 11. PERBANDINGAN AKHIR
# =====================================================

df_validasi = pd.DataFrame(hasil_validasi)

df_testing = pd.DataFrame(hasil_testing)

df_testing = df_testing.sort_values(
    by="MAE"
).reset_index(drop=True)

print("\n========== PERINGKAT HASIL TESTING ==========")

print(
    df_testing.to_string(index=False)
)


# =====================================================
# 12. ANALISIS UNDERPREDICTION
# =====================================================

print("\n========== ANALISIS UNDERPREDICTION ==========")

for kolom in [
    "Random_Forest_raw",
    "Random_Forest_corrected",
    "Ridge_Regression_raw",
    "Ridge_Regression_corrected",
    "Seasonal_Naive"
]:

    pred = prediksi_testing[kolom]

    jumlah_under = np.sum(pred < y_test.to_numpy())
    jumlah_over = np.sum(pred > y_test.to_numpy())

    print(f"\n{kolom}")
    print("Underprediction:", jumlah_under, "hari")
    print("Overprediction:", jumlah_over, "hari")


# =====================================================
# 13. MENYIMPAN HASIL
# =====================================================

df_validasi.to_csv(
    RESULT_DIR / "hasil_validasi_underprediction.csv",
    index=False
)

df_testing.to_csv(
    RESULT_DIR / "hasil_testing_underprediction.csv",
    index=False
)

prediksi_testing.to_csv(
    RESULT_DIR / "prediksi_underprediction.csv",
    index=False
)

joblib.dump(
    model_tersimpan,
    RESULT_DIR / "order_forecasting_underprediction.joblib"
)


print("\n========== PROSES SELESAI ==========")
print("Hasil berhasil disimpan di:")
print(RESULT_DIR)