# ==================================================
# MODEL 1 - EKSPERIMEN FEATURE ENGINEERING
# Order Forecasting - LaundryHub
# ==================================================

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================================
# 1. PATH
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders.csv"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(exist_ok=True)

# ==================================================
# 2. MEMBACA DATA
# ==================================================

df = pd.read_csv(DATA_PATH, parse_dates=["date"])

df = df.sort_values("date").reset_index(drop=True)

print("========== INFORMASI DATA ==========")
print("Jumlah data:", len(df))
print("Periode:", df["date"].min(), "sampai", df["date"].max())

# ==================================================
# 3. FEATURE ENGINEERING
# ==================================================

df["trend"] = np.arange(len(df))

# Fitur lag
df["lag_1"] = df["total_orders"].shift(1)
df["lag_7"] = df["total_orders"].shift(7)
df["lag_14"] = df["total_orders"].shift(14)

# Rolling mean
df["rolling_mean_7"] = (
    df["total_orders"]
    .shift(1)
    .rolling(7)
    .mean()
)

df["rolling_mean_14"] = (
    df["total_orders"]
    .shift(1)
    .rolling(14)
    .mean()
)

# Rolling standard deviation
df["rolling_std_7"] = (
    df["total_orders"]
    .shift(1)
    .rolling(7)
    .std()
)

# Rolling maximum
df["rolling_max_7"] = (
    df["total_orders"]
    .shift(1)
    .rolling(7)
    .max()
)

# ==================================================
# 4. MENENTUKAN FITUR
# ==================================================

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

data = df.dropna(subset=fitur_baru).copy()

X_lama = data[fitur_lama]
X_baru = data[fitur_baru]

y = data["total_orders"]

print("\nJumlah data setelah feature engineering:", len(data))
print("Jumlah fitur lama:", len(fitur_lama))
print("Jumlah fitur baru:", len(fitur_baru))

# ==================================================
# 5. PEMBAGIAN TRAINING DAN TESTING
# ==================================================

split_index = int(len(data) * 0.8)

X_lama_train = X_lama.iloc[:split_index]
X_lama_test = X_lama.iloc[split_index:]

X_baru_train = X_baru.iloc[:split_index]
X_baru_test = X_baru.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# ==================================================
# 6. PEMBAGIAN SUBTRAINING DAN VALIDATION
# ==================================================

val_index = int(len(X_lama_train) * 0.8)

X_lama_sub = X_lama_train.iloc[:val_index]
X_lama_val = X_lama_train.iloc[val_index:]

X_baru_sub = X_baru_train.iloc[:val_index]
X_baru_val = X_baru_train.iloc[val_index:]

y_sub = y_train.iloc[:val_index]
y_val = y_train.iloc[val_index:]

print("\n========== PEMBAGIAN DATA ==========")
print("Training:", len(y_train))
print("Testing:", len(y_test))
print("Subtraining:", len(y_sub))
print("Validation:", len(y_val))

# ==================================================
# 7. KONFIGURASI EKSPERIMEN
# ==================================================

eksperimen = [
    {
        "nama": "RF_Fitur_Lama",
        "model": "RF",
        "fitur": "lama"
    },
    {
        "nama": "RF_Fitur_Baru",
        "model": "RF",
        "fitur": "baru"
    },
    {
        "nama": "GB_Fitur_Lama",
        "model": "GB",
        "fitur": "lama"
    },
    {
        "nama": "GB_Fitur_Baru",
        "model": "GB",
        "fitur": "baru"
    }
]

def buat_model(jenis):

    if jenis == "RF":
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )

    elif jenis == "GB":
        return GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            random_state=42
        )

# ==================================================
# 8. EKSPERIMEN VALIDASI
# ==================================================

hasil_validasi = []

print("\n========== HASIL VALIDASI ==========")

for exp in eksperimen:

    if exp["fitur"] == "lama":
        X_sub = X_lama_sub
        X_val = X_lama_val
    else:
        X_sub = X_baru_sub
        X_val = X_baru_val

    model = buat_model(exp["model"])

    model.fit(X_sub, y_sub)

    pred = np.maximum(
        0,
        np.rint(model.predict(X_val))
    )

    mae = mean_absolute_error(y_val, pred)

    rmse = np.sqrt(
        mean_squared_error(y_val, pred)
    )

    r2 = r2_score(y_val, pred)

    hasil_validasi.append({
        "nama": exp["nama"],
        "model": exp["model"],
        "fitur": exp["fitur"],
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(
        exp["nama"],
        "| MAE:", round(mae, 3),
        "| RMSE:", round(rmse, 3),
        "| R2:", round(r2, 3)
    )

# ==================================================
# 9. PERINGKAT VALIDASI
# ==================================================

validasi_df = pd.DataFrame(hasil_validasi)

validasi_df = validasi_df.sort_values(
    ["MAE", "RMSE"]
).reset_index(drop=True)

print("\n========== PERINGKAT VALIDASI ==========")
print(validasi_df.round(3).to_string(index=False))

# ==================================================
# 10. EVALUASI TESTING
# ==================================================

hasil_testing = []

print("\n========== HASIL TESTING ==========")

for _, exp in validasi_df.iterrows():

    if exp["fitur"] == "lama":
        X_train_exp = X_lama_train
        X_test_exp = X_lama_test
    else:
        X_train_exp = X_baru_train
        X_test_exp = X_baru_test

    model = buat_model(exp["model"])

    model.fit(X_train_exp, y_train)

    pred = np.maximum(
        0,
        np.rint(model.predict(X_test_exp))
    )

    mae = mean_absolute_error(y_test, pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, pred)
    )

    r2 = r2_score(y_test, pred)

    hasil_testing.append({
        "Model": exp["nama"],
        "Jenis_Model": exp["model"],
        "Fitur": exp["fitur"],
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(
        exp["nama"],
        "| MAE:", round(mae, 3),
        "| RMSE:", round(rmse, 3),
        "| R2:", round(r2, 3)
    )

# ==================================================
# 11. PERBANDINGAN AKHIR
# ==================================================

testing_df = pd.DataFrame(hasil_testing)

testing_df = testing_df.sort_values(
    ["MAE", "RMSE"]
).reset_index(drop=True)

print("\n========== PERBANDINGAN AKHIR ==========")
print(testing_df.round(3).to_string(index=False))

# ==================================================
# 12. ANALISIS DAMPAK FITUR BARU
# ==================================================

print("\n========== DAMPAK PENAMBAHAN FITUR ==========")

for jenis in ["RF", "GB"]:

    lama = testing_df[
        testing_df["Model"] == f"{jenis}_Fitur_Lama"
    ]["MAE"].iloc[0]

    baru = testing_df[
        testing_df["Model"] == f"{jenis}_Fitur_Baru"
    ]["MAE"].iloc[0]

    perubahan = lama - baru

    print(f"\n{jenis}:")

    print("MAE fitur lama:", round(lama, 3))
    print("MAE fitur baru:", round(baru, 3))
    print("Perubahan MAE:", round(perubahan, 3))

    if perubahan > 0:
        print("Kesimpulan: Fitur baru meningkatkan performa.")
    elif perubahan < 0:
        print("Kesimpulan: Fitur baru menurunkan performa.")
    else:
        print("Kesimpulan: Tidak ada perubahan performa.")

# ==================================================
# 13. MENYIMPAN HASIL
# ==================================================

validasi_df.to_csv(
    RESULT_DIR / "hasil_validasi_feature_engineering.csv",
    index=False
)

testing_df.to_csv(
    RESULT_DIR / "hasil_testing_feature_engineering.csv",
    index=False
)

print("\n========== PROSES SELESAI ==========")
print("Hasil validasi dan testing berhasil disimpan.")
print("Lokasi:", RESULT_DIR)
