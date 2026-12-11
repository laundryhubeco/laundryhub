
# ==================================================
# MODEL 1 - EKSPERIMEN MODEL ALTERNATIF
# Order Forecasting - LaundryHub
# ==================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================================
# 1. MENENTUKAN PATH
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders.csv"
FIGURE_DIR = BASE_DIR / "figures"
RESULT_DIR = BASE_DIR / "results"

FIGURE_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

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
# 6. PEMBAGIAN SUBTRAINING DAN VALIDATION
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
# 7. KONFIGURASI MODEL
# ==================================================

configs = [

    # RANDOM FOREST TUNING - BENCHMARK
    {
        "nama": "RF_Tuning",
        "algoritma": "Random Forest",
        "n_estimators": 200,
        "max_depth": 5,
        "min_samples_leaf": 2
    },

    # GRADIENT BOOSTING
    {
        "nama": "GB_1",
        "algoritma": "Gradient Boosting",
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 2
    },
    {
        "nama": "GB_2",
        "algoritma": "Gradient Boosting",
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 2
    },
    {
        "nama": "GB_3",
        "algoritma": "Gradient Boosting",
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3
    },

    # HIST GRADIENT BOOSTING
    {
        "nama": "HGB_1",
        "algoritma": "HistGradientBoosting",
        "learning_rate": 0.05,
        "max_iter": 100,
        "max_leaf_nodes": 15,
        "l2_regularization": 1.0
    },
    {
        "nama": "HGB_2",
        "algoritma": "HistGradientBoosting",
        "learning_rate": 0.1,
        "max_iter": 200,
        "max_leaf_nodes": 15,
        "l2_regularization": 1.0
    },
    {
        "nama": "HGB_3",
        "algoritma": "HistGradientBoosting",
        "learning_rate": 0.05,
        "max_iter": 200,
        "max_leaf_nodes": 7,
        "l2_regularization": 2.0
    }
]

# ==================================================
# 8. FUNGSI MEMBUAT MODEL
# ==================================================

def buat_model(config):

    if config["algoritma"] == "Random Forest":

        return RandomForestRegressor(
            n_estimators=config["n_estimators"],
            max_depth=config["max_depth"],
            min_samples_leaf=config["min_samples_leaf"],
            random_state=42,
            n_jobs=-1
        )

    elif config["algoritma"] == "Gradient Boosting":

        return GradientBoostingRegressor(
            n_estimators=config["n_estimators"],
            learning_rate=config["learning_rate"],
            max_depth=config["max_depth"],
            random_state=42
        )

    elif config["algoritma"] == "HistGradientBoosting":

        return HistGradientBoostingRegressor(
            learning_rate=config["learning_rate"],
            max_iter=config["max_iter"],
            max_leaf_nodes=config["max_leaf_nodes"],
            l2_regularization=config["l2_regularization"],
            random_state=42
        )

# ==================================================
# 9. EKSPERIMEN PADA VALIDATION SET
# ==================================================

hasil_validasi = []

print("\n========== HASIL EKSPERIMEN VALIDASI ==========")

for config in configs:

    model = buat_model(config)

    model.fit(X_subtrain, y_subtrain)

    pred_val = model.predict(X_val)

    pred_val = np.maximum(0, np.rint(pred_val))

    mae = mean_absolute_error(y_val, pred_val)

    rmse = np.sqrt(
        mean_squared_error(y_val, pred_val)
    )

    r2 = r2_score(y_val, pred_val)

    hasil_validasi.append({
        "nama": config["nama"],
        "algoritma": config["algoritma"],
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "config": config
    })

    print(
        config["nama"],
        "| MAE:", round(mae, 2),
        "| RMSE:", round(rmse, 2),
        "| R2:", round(r2, 3)
    )

# ==================================================
# 10. PERINGKAT HASIL VALIDASI
# ==================================================

validasi_df = pd.DataFrame([
    {
        "Model": item["nama"],
        "Algoritma": item["algoritma"],
        "MAE": item["MAE"],
        "RMSE": item["RMSE"],
        "R2": item["R2"]
    }
    for item in hasil_validasi
])

validasi_df = validasi_df.sort_values(
    by=["MAE", "RMSE"],
    ascending=True
).reset_index(drop=True)

print("\n========== PERINGKAT MODEL VALIDASI ==========")
print(validasi_df.round(3).to_string(index=False))

# ==================================================
# 11. MEMILIH KONFIGURASI TERBAIK SETIAP ALGORITMA
# ==================================================

model_per_algoritma = {}

for item in hasil_validasi:

    algoritma = item["algoritma"]

    if algoritma not in model_per_algoritma:
        model_per_algoritma[algoritma] = item

    elif item["MAE"] < model_per_algoritma[algoritma]["MAE"]:
        model_per_algoritma[algoritma] = item

# ==================================================
# 12. EVALUASI AKHIR PADA TESTING SET
# ==================================================

hasil_testing = []

print("\n========== EVALUASI MODEL PADA TESTING SET ==========")

for algoritma, item in model_per_algoritma.items():

    config = item["config"]

    model = buat_model(config)

    # Melatih ulang menggunakan seluruh data training
    model.fit(X_train, y_train)

    pred_test = model.predict(X_test)

    pred_test = np.maximum(0, np.rint(pred_test))

    mae = mean_absolute_error(y_test, pred_test)

    rmse = np.sqrt(
        mean_squared_error(y_test, pred_test)
    )

    r2 = r2_score(y_test, pred_test)

    hasil_testing.append({
        "Model": item["nama"],
        "Algoritma": algoritma,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Konfigurasi": config
    })

    print(
        item["nama"],
        "| MAE:", round(mae, 2),
        "| RMSE:", round(rmse, 2),
        "| R2:", round(r2, 3)
    )

# ==================================================
# 13. PERBANDINGAN AKHIR
# ==================================================

testing_df = pd.DataFrame([
    {
        "Model": item["Model"],
        "Algoritma": item["Algoritma"],
        "MAE": item["MAE"],
        "RMSE": item["RMSE"],
        "R2": item["R2"]
    }
    for item in hasil_testing
])

testing_df = testing_df.sort_values(
    by=["MAE", "RMSE"],
    ascending=True
).reset_index(drop=True)

print("\n========== PERBANDINGAN AKHIR TESTING ==========")
print(testing_df.round(3).to_string(index=False))

# ==================================================
# 14. MENYIMPAN HASIL EKSPERIMEN
# ==================================================

validasi_df.to_csv(
    RESULT_DIR / "hasil_validasi_model_alternatif.csv",
    index=False
)

testing_df.to_csv(
    RESULT_DIR / "hasil_testing_model_alternatif.csv",
    index=False
)

# ==================================================
# 15. VISUALISASI PERBANDINGAN MODEL
# ==================================================

plt.figure(figsize=(10, 6))

plt.bar(
    testing_df["Model"],
    testing_df["MAE"]
)

plt.title("Perbandingan MAE Model Order Forecasting")
plt.xlabel("Model")
plt.ylabel("Mean Absolute Error (MAE)")
plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "perbandingan_model_alternatif_mae.png",
    dpi=300
)

plt.close()

plt.figure(figsize=(10, 6))

plt.bar(
    testing_df["Model"],
    testing_df["RMSE"]
)

plt.title("Perbandingan RMSE Model Order Forecasting")
plt.xlabel("Model")
plt.ylabel("Root Mean Squared Error (RMSE)")
plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "perbandingan_model_alternatif_rmse.png",
    dpi=300
)

plt.close()

print("\n========== PROSES SELESAI ==========")
print("Hasil validasi:", RESULT_DIR / "hasil_validasi_model_alternatif.csv")
print("Hasil testing :", RESULT_DIR / "hasil_testing_model_alternatif.csv")
print("Grafik MAE    :", FIGURE_DIR / "perbandingan_model_alternatif_mae.png")
print("Grafik RMSE   :", FIGURE_DIR / "perbandingan_model_alternatif_rmse.png")
