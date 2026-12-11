
from pathlib import Path
import pandas as pd
import numpy as np


# =========================================================
# 1. KONFIGURASI
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = BASE_DIR / "results"

INPUT_PATH = RESULT_DIR / "hasil_validasi_model_supabase.csv"

# Kolom yang wajib tersedia
REQUIRED_COLUMNS = [
    "date",
    "model",
    "actual_orders",
    "predicted_orders",
    "error",
    "abs_error",
    "category"
]


# =========================================================
# 2. MEMBACA DAN MEMERIKSA DATA
# =========================================================

print("=" * 65)
print("ANALISIS HASIL VALIDASI MODEL ORDER FORECASTING")
print("=" * 65)

df = pd.read_csv(INPUT_PATH, parse_dates=["date"])

missing_columns = [
    col for col in REQUIRED_COLUMNS
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Kolom tidak ditemukan: {missing_columns}"
    )

if df.empty:
    raise ValueError("File hasil validasi tidak memiliki data.")

print("\nINFORMASI DATA")
print("Jumlah baris:", len(df))
print("Jumlah model:", df["model"].nunique())
print("Daftar model:", df["model"].unique().tolist())
print("Periode:", df["date"].min().date(),
      "sampai", df["date"].max().date())


# =========================================================
# 3. VALIDASI KONSISTENSI ERROR
# =========================================================

df["calculated_error"] = (
    df["actual_orders"] - df["predicted_orders"]
)

df["calculated_abs_error"] = (
    df["calculated_error"].abs()
)

error_consistent = np.allclose(
    df["error"],
    df["calculated_error"],
    atol=0.001,
    rtol=0
)

abs_error_consistent = np.allclose(
    df["abs_error"],
    df["calculated_abs_error"],
    atol=0.001,
    rtol=0
)

print("\n========== VALIDASI ERROR ==========")
print("Error konsisten:", error_consistent)
print("Absolute error konsisten:", abs_error_consistent)

if not error_consistent or not abs_error_consistent:
    raise ValueError(
        "Perhitungan error pada file hasil validasi tidak konsisten."
    )


# =========================================================
# 4. FUNGSI EVALUASI MODEL
# =========================================================

def evaluate_model(data):

    actual = data["actual_orders"].to_numpy(dtype=float)
    predicted = data["predicted_orders"].to_numpy(dtype=float)
    error = actual - predicted

    nonzero_mask = actual != 0

    if nonzero_mask.any():
        mape = np.mean(
            np.abs(error[nonzero_mask] / actual[nonzero_mask])
        ) * 100
    else:
        mape = np.nan

    return pd.Series({
        "jumlah_prediksi": len(data),
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "MAPE_nonzero_pct": mape,
        "Bias": np.mean(predicted - actual),
        "underprediction_pct": np.mean(error > 0) * 100,
        "overprediction_pct": np.mean(error < 0) * 100,
        "prediksi_tepat_pct": np.mean(error == 0) * 100,
        "rata_rata_aktual": np.mean(actual),
        "rata_rata_prediksi": np.mean(predicted),
        "error_maksimum": np.max(np.abs(error))
    })


# =========================================================
# 5. EVALUASI KESELURUHAN
# =========================================================

print("\n========== EVALUASI KESELURUHAN ==========")

overall = (
    df.groupby("model")
    .apply(evaluate_model, include_groups=False)
    .round(3)
)

print(overall.to_string())

overall.to_csv(
    RESULT_DIR / "analisis_keseluruhan_model.csv"
)


# =========================================================
# 6. EVALUASI PER FOLD
# =========================================================

print("\n========== EVALUASI PER FOLD ==========")

if "fold" in df.columns:

    per_fold = (
        df.groupby(["fold", "model"])
        .apply(evaluate_model, include_groups=False)
        .round(3)
    )

    print(per_fold.to_string())

    per_fold.to_csv(
        RESULT_DIR / "analisis_per_fold_model.csv"
    )

else:
    print("Kolom fold tidak ditemukan. Analisis dilewati.")


# =========================================================
# 7. EVALUASI PER KATEGORI
# =========================================================

print("\n========== EVALUASI PER KATEGORI ==========")

per_category = (
    df.groupby(["category", "model"])
    .apply(evaluate_model, include_groups=False)
    .round(3)
)

print(per_category.to_string())

per_category.to_csv(
    RESULT_DIR / "analisis_per_kategori_model.csv"
)


# =========================================================
# 8. ANALISIS UNDERPREDICTION
# =========================================================

print("\n========== ANALISIS UNDERPREDICTION ==========")

under_analysis = (
    df.assign(
        underprediction=df["error"] > 0,
        overprediction=df["error"] < 0,
        exact_prediction=df["error"] == 0
    )
    .groupby("model")
    .agg(
        jumlah_prediksi=("error", "count"),
        jumlah_underprediction=("underprediction", "sum"),
        jumlah_overprediction=("overprediction", "sum"),
        jumlah_prediksi_tepat=("exact_prediction", "sum")
    )
)

under_analysis["underprediction_pct"] = (
    under_analysis["jumlah_underprediction"]
    / under_analysis["jumlah_prediksi"] * 100
)

under_analysis["overprediction_pct"] = (
    under_analysis["jumlah_overprediction"]
    / under_analysis["jumlah_prediksi"] * 100
)

under_analysis = under_analysis.round(3)

print(under_analysis.to_string())

under_analysis.to_csv(
    RESULT_DIR / "analisis_underprediction_model.csv"
)


# =========================================================
# 9. CONTOH PREDIKSI PESANAN TINGGI
# =========================================================

print("\n========== CONTOH PREDIKSI PESANAN TINGGI ==========")

high_orders = df[
    df["category"] == "Pesanan Tinggi"
]

if not high_orders.empty:

    for model in df["model"].unique():

        print(f"\nModel: {model}")

        sample = high_orders[
            high_orders["model"] == model
        ][
            ["date", "actual_orders", "predicted_orders", "error"]
        ].head(10)

        print(sample.to_string(index=False))

else:
    print("Tidak ditemukan kategori Pesanan Tinggi.")


# =========================================================
# 10. PEMERIKSAAN JUMLAH PREDIKSI
# =========================================================

print("\n========== PEMERIKSAAN JUMLAH PREDIKSI ==========")

prediction_counts = df.groupby("model").size()

print(prediction_counts.to_string())

print(
    "\nJumlah target unik:",
    df["date"].nunique()
)

print(
    "Jumlah seluruh hasil prediksi:",
    len(df)
)

print(
    "Catatan: satu tanggal dapat memiliki prediksi "
    "dari beberapa model."
)


# =========================================================
# 11. KESIMPULAN OTOMATIS
# =========================================================

print("\n========== KESIMPULAN MODEL ==========")

best_mae = overall["MAE"].idxmin()
best_rmse = overall["RMSE"].idxmin()
best_mape = overall["MAPE_nonzero_pct"].idxmin()

print("Model dengan MAE terendah :", best_mae)
print("Model dengan RMSE terendah:", best_rmse)
print("Model dengan MAPE terendah:", best_mape)

print("\nInterpretasi:")
print(
    f"{best_mae} memiliki rata-rata kesalahan absolut "
    "paling rendah."
)

print(
    f"{best_rmse} memiliki akar rata-rata kuadrat kesalahan "
    "paling rendah."
)

print(
    f"{best_mape} memiliki persentase kesalahan relatif "
    "paling rendah pada target nonzero."
)


# =========================================================
# 12. SELESAI
# =========================================================

print("\n========== FILE HASIL ANALISIS ==========")

print("1. analisis_keseluruhan_model.csv")
print("2. analisis_per_fold_model.csv")
print("3. analisis_per_kategori_model.csv")
print("4. analisis_underprediction_model.csv")

print("\nSemua analisis berhasil disimpan.")
print("=" * 65)
