
import pandas as pd
import numpy as np

from pathlib import Path
from scipy.stats import wilcoxon


# =====================================================
# 1. KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = BASE_DIR / "results"

INPUT_PATH = RESULT_DIR / "hasil_nested_walk_forward.csv"

OUTPUT_DETAIL = RESULT_DIR / "analisis_paired_detail.csv"
OUTPUT_SUMMARY = RESULT_DIR / "analisis_paired_keseluruhan.csv"
OUTPUT_FOLD = RESULT_DIR / "analisis_paired_per_fold.csv"
OUTPUT_CATEGORY = RESULT_DIR / "analisis_paired_per_kategori.csv"

print("=" * 65)
print("ANALISIS PERBANDINGAN BERPASANGAN")
print("=" * 65)


# =====================================================
# 2. MEMBACA DATA
# =====================================================

df = pd.read_csv(INPUT_PATH, parse_dates=["date"])

required_columns = [
    "outer_fold",
    "date",
    "actual_orders",
    "model",
    "predicted_orders",
    "abs_error",
    "category"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Kolom tidak ditemukan: {missing_columns}"
    )

print("Jumlah baris sumber:", len(df))


# =====================================================
# 3. MEMISAHKAN HASIL MODEL
# =====================================================

ridge = df[
    df["model"] == "Ridge_Baseline"
].copy()

weighted = df[
    df["model"] == "Weighted_Ridge_Nested"
].copy()

if ridge.empty or weighted.empty:
    raise ValueError("Data salah satu model tidak ditemukan.")

keys = ["outer_fold", "date"]

if ridge.duplicated(keys).any():
    raise ValueError("Terdapat duplikasi tanggal pada Ridge.")

if weighted.duplicated(keys).any():
    raise ValueError("Terdapat duplikasi tanggal pada Weighted Ridge.")


# =====================================================
# 4. MENGGABUNGKAN PREDIKSI
# =====================================================

ridge = ridge[
    keys + [
        "actual_orders",
        "predicted_orders",
        "abs_error",
        "category"
    ]
]

weighted = weighted[
    keys + [
        "actual_orders",
        "predicted_orders",
        "abs_error",
        "category",
        "weight_high"
    ]
]

paired = ridge.merge(
    weighted,
    on=keys,
    how="outer",
    suffixes=("_ridge", "_weighted"),
    indicator=True,
    validate="one_to_one"
)

if not (paired["_merge"] == "both").all():
    raise ValueError(
        "Tanggal pengujian kedua model tidak cocok."
    )

if not (
    paired["actual_orders_ridge"]
    == paired["actual_orders_weighted"]
).all():
    raise ValueError(
        "Nilai aktual kedua model tidak cocok."
    )

if not (
    paired["category_ridge"]
    == paired["category_weighted"]
).all():
    raise ValueError(
        "Kategori kedua model tidak cocok."
    )

paired["actual_orders"] = paired["actual_orders_ridge"]

paired["ridge_abs_error"] = paired["abs_error_ridge"]
paired["weighted_abs_error"] = paired["abs_error_weighted"]

# Negatif berarti Weighted Ridge lebih baik.
# Positif berarti Ridge lebih baik.

paired["selisih_abs_error"] = (
    paired["weighted_abs_error"]
    - paired["ridge_abs_error"]
)

paired["hasil_perbandingan"] = np.select(
    [
        paired["selisih_abs_error"] < 0,
        paired["selisih_abs_error"] > 0
    ],
    [
        "Weighted Ridge lebih baik",
        "Ridge lebih baik"
    ],
    default="Sama"
)

print("\nJumlah tanggal yang dibandingkan:", len(paired))


# =====================================================
# 5. ANALISIS KESELURUHAN
# =====================================================

total = len(paired)

lebih_baik = (
    paired["hasil_perbandingan"]
    == "Weighted Ridge lebih baik"
).sum()

lebih_buruk = (
    paired["hasil_perbandingan"]
    == "Ridge lebih baik"
).sum()

sama = (
    paired["hasil_perbandingan"]
    == "Sama"
).sum()

ridge_mae = paired["ridge_abs_error"].mean()
weighted_mae = paired["weighted_abs_error"].mean()

selisih_mae = weighted_mae - ridge_mae

print("\n========== PERBANDINGAN KESELURUHAN ==========")

print("Total tanggal:", total)
print("Weighted Ridge lebih baik:", lebih_baik)
print("Ridge lebih baik:", lebih_buruk)
print("Hasil sama:", sama)

print("\nMAE Ridge:", round(ridge_mae, 3))
print("MAE Weighted Ridge:", round(weighted_mae, 3))
print("Selisih MAE:", round(selisih_mae, 3))


# =====================================================
# 6. UJI WILCOXON BERPASANGAN
# =====================================================

ridge_errors = paired["ridge_abs_error"].to_numpy()
weighted_errors = paired["weighted_abs_error"].to_numpy()

difference = weighted_errors - ridge_errors

if np.allclose(difference, 0):

    statistic = 0.0
    p_value = 1.0

else:

    test_result = wilcoxon(
        ridge_errors,
        weighted_errors,
        alternative="two-sided",
        zero_method="wilcox",
        method="auto"
    )

    statistic = test_result.statistic
    p_value = test_result.pvalue

print("\n========== UJI WILCOXON ==========")

print("Statistik Wilcoxon:", round(statistic, 3))
print("P-value:", round(p_value, 6))

if p_value < 0.05:
    print(
        "Hasil: terdapat perbedaan yang signifikan "
        "secara statistik."
    )
else:
    print(
        "Hasil: belum terdapat bukti perbedaan "
        "yang signifikan secara statistik."
    )


# =====================================================
# 7. ANALISIS PER FOLD
# =====================================================

print("\n========== PER OUTER FOLD ==========")

fold_results = []

for fold, group in paired.groupby("outer_fold"):

    mae_ridge = group["ridge_abs_error"].mean()

    mae_weighted = group["weighted_abs_error"].mean()

    wins = (
        group["hasil_perbandingan"]
        == "Weighted Ridge lebih baik"
    ).sum()

    losses = (
        group["hasil_perbandingan"]
        == "Ridge lebih baik"
    ).sum()

    ties = (
        group["hasil_perbandingan"]
        == "Sama"
    ).sum()

    fold_results.append({
        "outer_fold": fold,
        "Jumlah_Tanggal": len(group),
        "MAE_Ridge": mae_ridge,
        "MAE_Weighted": mae_weighted,
        "Selisih_MAE": mae_weighted - mae_ridge,
        "Weighted_Lebih_Baik": wins,
        "Ridge_Lebih_Baik": losses,
        "Sama": ties
    })

fold_df = pd.DataFrame(fold_results)

print(fold_df.round(3).to_string(index=False))


# =====================================================
# 8. ANALISIS PER KATEGORI
# =====================================================

print("\n========== PER KATEGORI ==========")

category_results = []

for category, group in paired.groupby("category_ridge"):

    mae_ridge = group["ridge_abs_error"].mean()

    mae_weighted = group["weighted_abs_error"].mean()

    wins = (
        group["hasil_perbandingan"]
        == "Weighted Ridge lebih baik"
    ).sum()

    losses = (
        group["hasil_perbandingan"]
        == "Ridge lebih baik"
    ).sum()

    ties = (
        group["hasil_perbandingan"]
        == "Sama"
    ).sum()

    category_results.append({
        "Kategori": category,
        "Jumlah_Tanggal": len(group),
        "MAE_Ridge": mae_ridge,
        "MAE_Weighted": mae_weighted,
        "Selisih_MAE": mae_weighted - mae_ridge,
        "Weighted_Lebih_Baik": wins,
        "Ridge_Lebih_Baik": losses,
        "Sama": ties
    })

category_df = pd.DataFrame(category_results)

print(category_df.round(3).to_string(index=False))


# =====================================================
# 9. MENYIMPAN RINGKASAN
# =====================================================

summary_df = pd.DataFrame([{
    "Jumlah_Tanggal": total,
    "Weighted_Lebih_Baik": lebih_baik,
    "Ridge_Lebih_Baik": lebih_buruk,
    "Sama": sama,
    "MAE_Ridge": ridge_mae,
    "MAE_Weighted": weighted_mae,
    "Selisih_MAE": selisih_mae,
    "Wilcoxon_Statistic": statistic,
    "Wilcoxon_P_Value": p_value
}])

paired.to_csv(OUTPUT_DETAIL, index=False)
summary_df.to_csv(OUTPUT_SUMMARY, index=False)
fold_df.to_csv(OUTPUT_FOLD, index=False)
category_df.to_csv(OUTPUT_CATEGORY, index=False)


# =====================================================
# 10. SELESAI
# =====================================================

print("\n========== FILE BERHASIL DISIMPAN ==========")

print(OUTPUT_DETAIL.name)
print(OUTPUT_SUMMARY.name)
print(OUTPUT_FOLD.name)
print(OUTPUT_CATEGORY.name)

print("\n========== ANALISIS SELESAI ==========")
