# ==================================================
# MODEL 1 - TUNING ORDER FORECASTING
# LaundryHub
# ==================================================

import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==================================================
# 1. MENENTUKAN PATH
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# ==================================================
# 2. MEMBACA DATASET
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

df["lag_1"] = df["total_orders"].shift(1)
df["lag_7"] = df["total_orders"].shift(7)

df["rolling_mean_7"] = (
    df["total_orders"]
    .shift(1)
    .rolling(window=7)
    .mean()
)

# ==================================================
# 4. FITUR DAN TARGET
# ==================================================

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
    "rolling_mean_7"
]

target = "total_orders"

data = df.dropna(subset=features).copy()

X = data[features]
y = data[target]

print("\nJumlah data setelah feature engineering:", len(data))

# ==================================================
# 5. PEMBAGIAN DATA TRAINING DAN TESTING
# ==================================================

split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\n========== PEMBAGIAN DATA ==========")
print("Training:", len(X_train))
print("Testing :", len(X_test))

# ==================================================
# 6. PEMBAGIAN TRAINING DAN VALIDATION
# ==================================================

val_index = int(len(X_train) * 0.8)

X_subtrain = X_train.iloc[:val_index]
X_val = X_train.iloc[val_index:]

y_subtrain = y_train.iloc[:val_index]
y_val = y_train.iloc[val_index:]

print("\n========== PEMBAGIAN VALIDASI ==========")
print("Subtraining:", len(X_subtrain))
print("Validation :", len(X_val))

# ==================================================
# 7. KONFIGURASI RANDOM FOREST
# ==================================================

configs = [
    {
        "nama": "RF_Baseline",
        "n_estimators": 300,
        "max_depth": 8,
        "min_samples_leaf": 2
    },
    {
        "nama": "RF_1",
        "n_estimators": 200,
        "max_depth": 5,
        "min_samples_leaf": 2
    },
    {
        "nama": "RF_2",
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_leaf": 2
    },
    {
        "nama": "RF_3",
        "n_estimators": 500,
        "max_depth": 12,
        "min_samples_leaf": 2
    },
    {
        "nama": "RF_4",
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 3
    },
    {
        "nama": "RF_5",
        "n_estimators": 500,
        "max_depth": 8,
        "min_samples_leaf": 4
    }
]

# ==================================================
# 8. EKSPERIMEN TUNING
# ==================================================

hasil_tuning = []

print("\n========== HASIL EKSPERIMEN TUNING ==========")

for config in configs:

    model = RandomForestRegressor(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        min_samples_leaf=config["min_samples_leaf"],
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_subtrain, y_subtrain)

    pred_val = model.predict(X_val)
    pred_val = np.maximum(0, np.rint(pred_val))

    mae = mean_absolute_error(y_val, pred_val)

    rmse = np.sqrt(
        mean_squared_error(y_val, pred_val)
    )

    hasil_tuning.append({
        "konfigurasi": config["nama"],
        "n_estimators": config["n_estimators"],
        "max_depth": config["max_depth"],
        "min_samples_leaf": config["min_samples_leaf"],
        "MAE": mae,
        "RMSE": rmse
    })

    print(
        config["nama"],
        "| MAE:", round(mae, 2),
        "| RMSE:", round(rmse, 2)
    )

# ==================================================
# 9. MEMILIH MODEL TERBAIK
# ==================================================

hasil_df = pd.DataFrame(hasil_tuning)

hasil_df = hasil_df.sort_values(
    by="MAE",
    ascending=True
).reset_index(drop=True)

print("\n========== PERINGKAT MODEL ==========")
print(hasil_df.round(3).to_string(index=False))

best_name = hasil_df.loc[0, "konfigurasi"]

best_config = next(
    config for config in configs
    if config["nama"] == best_name
)

print("\nKonfigurasi terbaik:", best_name)

# ==================================================
# 10. TRAIN ULANG MODEL TERBAIK
# ==================================================

best_model = RandomForestRegressor(
    n_estimators=best_config["n_estimators"],
    max_depth=best_config["max_depth"],
    min_samples_leaf=best_config["min_samples_leaf"],
    random_state=42,
    n_jobs=-1
)

# Menggunakan seluruh data training
best_model.fit(X_train, y_train)

# ==================================================
# 11. EVALUASI PADA DATA TESTING
# ==================================================

y_pred = best_model.predict(X_test)
y_pred = np.maximum(0, np.rint(y_pred))

test_mae = mean_absolute_error(y_test, y_pred)

test_rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

# Baseline Seasonal Naive
baseline_pred = data["lag_7"].iloc[split_index:].values

baseline_mae = mean_absolute_error(
    y_test, baseline_pred
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_pred)
)

# Model awal: konfigurasi Random Forest pada script 04
original_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=2,
    random_state=42
)

original_model.fit(X_train, y_train)

original_pred = original_model.predict(X_test)
original_pred = np.maximum(0, np.rint(original_pred))

original_mae = mean_absolute_error(y_test, original_pred)

original_rmse = np.sqrt(
    mean_squared_error(y_test, original_pred)
)

print("\n========== PERBANDINGAN AKHIR DATA TESTING ==========")

print("\nSEASONAL NAIVE")
print("MAE :", round(baseline_mae, 2))
print("RMSE:", round(baseline_rmse, 2))

print("\nRANDOM FOREST AWAL")
print("MAE :", round(original_mae, 2))
print("RMSE:", round(original_rmse, 2))

print("\nRANDOM FOREST TUNING")
print("Konfigurasi:", best_name)
print("MAE :", round(test_mae, 2))
print("RMSE:", round(test_rmse, 2))

# ==================================================
# 12. ANALISIS ERROR MODEL TERBAIK
# ==================================================

hasil_test = pd.DataFrame({
    "tanggal": data["date"].iloc[split_index:].values,
    "aktual": y_test.values,
    "prediksi": y_pred
})

hasil_test["error"] = (
    hasil_test["aktual"] - hasil_test["prediksi"]
)

print("\n========== ANALISIS ERROR MODEL TUNING ==========")

print("Rata-rata error:", round(hasil_test["error"].mean(), 2))

print(
    "Prediksi terlalu rendah:",
    (hasil_test["error"] > 0).sum()
)

print(
    "Prediksi terlalu tinggi:",
    (hasil_test["error"] < 0).sum()
)

# ==================================================
# 13. MENYIMPAN MODEL TUNING
# ==================================================

joblib.dump(
    {
        "model": best_model,
        "features": features,
        "config": best_config
    },
    MODEL_DIR / "order_forecasting_tuned.joblib"
)

print("\nModel tuning berhasil disimpan!")
print("Lokasi:", MODEL_DIR / "order_forecasting_tuned.joblib")
