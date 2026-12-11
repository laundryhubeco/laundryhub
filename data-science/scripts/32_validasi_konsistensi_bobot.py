
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = BASE_DIR / "results"

FILE_TUNING = RESULT_DIR / "hasil_tuning_bobot.csv"
FILE_VALIDASI = RESULT_DIR / "hasil_validasi_model_supabase.csv"

# ============================================================
# 1. MEMUAT HASIL
# ============================================================

tuning = pd.read_csv(FILE_TUNING)
validasi = pd.read_csv(FILE_VALIDASI)

tuning["date"] = pd.to_datetime(tuning["date"])
validasi["date"] = pd.to_datetime(validasi["date"])

print("=" * 65)
print("VALIDASI KONSISTENSI DAN STABILITAS BOBOT")
print("=" * 65)

# ============================================================
# 2. EVALUASI PER FOLD
# ============================================================

def evaluasi(data):
    aktual = data["actual_orders"]
    prediksi = data["predicted_orders"]

    return {
        "Jumlah": len(data),
        "MAE": mean_absolute_error(aktual, prediksi),
        "RMSE": np.sqrt(
            mean_squared_error(aktual, prediksi)
        ),
        "Bias": (prediksi - aktual).mean(),
        "Underprediction_pct": (
            (prediksi < aktual).mean() * 100
        )
    }


print("\n========== HASIL PER FOLD ==========")

hasil_fold = []

for bobot in sorted(tuning["weight_high"].unique()):

    for fold in sorted(tuning["fold"].unique()):

        subset = tuning[
            (tuning["weight_high"] == bobot)
            & (tuning["fold"] == fold)
        ]

        metrik = evaluasi(subset)

        hasil_fold.append({
            "Bobot": bobot,
            "Fold": fold,
            **metrik
        })

df_fold = pd.DataFrame(hasil_fold)

print(
    df_fold.round(3).to_string(index=False)
)

# ============================================================
# 3. PEMERIKSAAN KONSISTENSI RIDGE
# ============================================================

print("\n========== PEMERIKSAAN KONSISTENSI RIDGE ==========")

ridge_lama = validasi[
    validasi["model"] == "Ridge"
][[
    "fold",
    "date",
    "actual_orders",
    "predicted_orders"
]].copy()

ridge_bobot_1 = tuning[
    tuning["weight_high"] == 1.0
][[
    "fold",
    "date",
    "actual_orders",
    "predicted_orders"
]].copy()

perbandingan = ridge_lama.merge(
    ridge_bobot_1,
    on=["fold", "date"],
    suffixes=("_script29", "_script31"),
    how="outer",
    indicator=True
)

perbandingan["selisih_prediksi"] = (
    perbandingan["predicted_orders_script31"]
    - perbandingan["predicted_orders_script29"]
)

cocok = (
    (perbandingan["_merge"] == "both")
    & (perbandingan["actual_orders_script29"]
       == perbandingan["actual_orders_script31"])
    & (perbandingan["predicted_orders_script29"]
       == perbandingan["predicted_orders_script31"])
)

print("Jumlah tanggal dibandingkan:", len(perbandingan))
print("Prediksi yang sama:", int(cocok.sum()))
print("Prediksi yang berbeda:", int((~cocok).sum()))

if cocok.all():
    print("\nHASIL: Prediksi Ridge kedua script identik.")
else:
    print("\nHASIL: Ditemukan perbedaan prediksi.")

    print("\nContoh perbedaan:")
    print(
        perbandingan.loc[
            ~cocok,
            [
                "fold",
                "date",
                "actual_orders_script29",
                "predicted_orders_script29",
                "predicted_orders_script31",
                "selisih_prediksi"
            ]
        ].head(15).to_string(index=False)
    )

# ============================================================
# 4. RINGKASAN STABILITAS BOBOT
# ============================================================

print("\n========== RINGKASAN STABILITAS ==========")

stabilitas = df_fold.groupby("Bobot").agg(
    rata_rata_MAE=("MAE", "mean"),
    variasi_MAE=("MAE", "std"),
    rata_rata_RMSE=("RMSE", "mean"),
    rata_rata_Bias=("Bias", "mean"),
    rata_rata_Underprediction=(
        "Underprediction_pct", "mean"
    )
).round(3)

print(stabilitas)

# ============================================================
# 5. SIMPAN HASIL
# ============================================================

df_fold.to_csv(
    RESULT_DIR / "hasil_validasi_per_fold_bobot.csv",
    index=False
)

stabilitas.to_csv(
    RESULT_DIR / "ringkasan_stabilitas_bobot.csv"
)

perbandingan.to_csv(
    RESULT_DIR / "pemeriksaan_konsistensi_ridge.csv",
    index=False
)

print("\n========== FILE BERHASIL DISIMPAN ==========")
print("hasil_validasi_per_fold_bobot.csv")
print("ringkasan_stabilitas_bobot.csv")
print("pemeriksaan_konsistensi_ridge.csv")

print("\n========== PEMERIKSAAN SELESAI ==========")
