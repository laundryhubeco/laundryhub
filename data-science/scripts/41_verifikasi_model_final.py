
import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# =====================================================
# 1. KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "dataset" / "daily_orders_real_supabase.csv"
MODEL_DIR = BASE_DIR / "models"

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

MODEL_FILES = {
    "Ridge_Baseline":
        MODEL_DIR / "order_forecasting_ridge_final.joblib",

    "Weighted_Ridge":
        MODEL_DIR / "order_forecasting_weighted_ridge_final.joblib"
}

print("=" * 65)
print("VERIFIKASI ARTEFAK MODEL FINAL - LAUNDRYHUB")
print("=" * 65)


# =====================================================
# 2. MEMBACA DATA DAN MEMBANGUN FITUR
# =====================================================

df = pd.read_csv(DATA_PATH, parse_dates=["date"])

df = df.sort_values("date").reset_index(drop=True)

df["trend"] = np.arange(len(df))

df["lag_1"] = df["total_orders"].shift(1)
df["lag_7"] = df["total_orders"].shift(7)
df["lag_14"] = df["total_orders"].shift(14)

previous_orders = df["total_orders"].shift(1)

df["rolling_mean_7"] = previous_orders.rolling(7).mean()
df["rolling_mean_14"] = previous_orders.rolling(14).mean()
df["rolling_std_7"] = previous_orders.rolling(7).std()
df["rolling_max_7"] = previous_orders.rolling(7).max()

test_data = df.dropna(subset=FEATURES).copy()

X_test = test_data[FEATURES].astype(float)

if X_test.empty:
    raise ValueError("Tidak tersedia data untuk pengujian.")

if not np.isfinite(X_test.to_numpy()).all():
    raise ValueError("Fitur mengandung nilai tidak valid.")

# Gunakan beberapa baris terakhir untuk smoke test.
X_sample = X_test.tail(5)


# =====================================================
# 3. MEMERIKSA DAN MEMUAT MODEL
# =====================================================

print("\n========== PEMERIKSAAN FILE MODEL ==========")

verification_results = []

for model_name, model_path in MODEL_FILES.items():

    print(f"\nModel: {model_name}")

    if not model_path.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {model_path}"
        )

    bundle = joblib.load(model_path)

    if not isinstance(bundle, dict):
        raise ValueError("Format bundle model tidak sesuai.")

    if "model" not in bundle or "metadata" not in bundle:
        raise ValueError("Bundle model tidak memiliki metadata.")

    model = bundle["model"]
    metadata = bundle["metadata"]

    if metadata["model_name"] != model_name:
        raise ValueError("Nama model pada metadata tidak cocok.")

    if metadata["features"] != FEATURES:
        raise ValueError("Daftar fitur model tidak cocok.")

    if metadata["target"] != "total_orders":
        raise ValueError("Target model tidak cocok.")

    if list(model.feature_names_in_) != FEATURES:
        raise ValueError("Fitur model tersimpan tidak cocok.")

    if not hasattr(model, "predict"):
        raise ValueError("Model tidak memiliki fungsi predict.")

    print("File model: ditemukan")
    print("Metadata: valid")
    print("Jumlah fitur:", len(metadata["features"]))
    print("Jumlah data training:", metadata["training_rows"])
    print("Alpha:", metadata["alpha"])
    print("Bobot pesanan tinggi:", metadata["selected_weight_high"])


    # =================================================
    # 4. SMOKE TEST PREDIKSI
    # =================================================

    prediction = model.predict(X_sample)

    if len(prediction) != len(X_sample):
        raise ValueError("Jumlah hasil prediksi tidak sesuai.")

    if not np.isfinite(prediction).all():
        raise ValueError("Prediksi mengandung nilai tidak valid.")

    rounded_prediction = np.maximum(
        0,
        np.rint(prediction)
    ).astype(int)

    print("\nSmoke test prediksi: BERHASIL")

    for i, value in enumerate(rounded_prediction):
        print(
            f"Sampel {i + 1}: "
            f"Prediksi {value} pesanan"
        )

    verification_results.append({
        "Model": model_name,
        "File": model_path.name,
        "Status_File": "OK",
        "Status_Metadata": "OK",
        "Jumlah_Fitur": len(FEATURES),
        "Status_Prediksi": "OK",
        "Jumlah_Sampel": len(prediction)
    })


# =====================================================
# 5. RINGKASAN VERIFIKASI
# =====================================================

result_df = pd.DataFrame(verification_results)

print("\n========== RINGKASAN VERIFIKASI ==========")

print(result_df.to_string(index=False))

output_path = (
    BASE_DIR / "results" / "verifikasi_model_final.csv"
)

result_df.to_csv(output_path, index=False)

print("\nFile verifikasi disimpan:")
print(output_path)

print("\n========== VERIFIKASI MODEL SELESAI ==========")
