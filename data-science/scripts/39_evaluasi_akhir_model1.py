
import pandas as pd
import numpy as np
from pathlib import Path


# =====================================================
# 1. KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = BASE_DIR / "results"

INPUT_PATH = RESULT_DIR / "hasil_nested_walk_forward.csv"

OUTPUT_METRIC = RESULT_DIR / "evaluasi_akhir_model1.csv"
OUTPUT_FOLD = RESULT_DIR / "evaluasi_akhir_per_fold_model1.csv"
OUTPUT_CATEGORY = RESULT_DIR / "evaluasi_akhir_per_kategori_model1.csv"
OUTPUT_PREDICTION = RESULT_DIR / "prediksi_evaluasi_akhir_model1.csv"
OUTPUT_REPORT = RESULT_DIR / "kesimpulan_model1.txt"

MODELS = [
    "Ridge_Baseline",
    "Weighted_Ridge_Nested"
]

print("=" * 65)
print("EVALUASI AKHIR MODEL 1 - LAUNDRYHUB")
print("=" * 65)


# =====================================================
# 2. MEMBACA HASIL NESTED WALK-FORWARD
# =====================================================

df = pd.read_csv(INPUT_PATH, parse_dates=["date"])

required_columns = [
    "outer_fold",
    "date",
    "actual_orders",
    "predicted_orders",
    "model",
    "category"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Kolom tidak ditemukan: {missing}")

df = df[df["model"].isin(MODELS)].copy()

if df.empty:
    raise ValueError("Data prediksi model tidak ditemukan.")

# Pastikan tidak ada prediksi ganda.
if df.duplicated(["model", "outer_fold", "date"]).any():
    raise ValueError("Ditemukan prediksi duplikat.")

# Hitung ulang metrik dari nilai aktual dan prediksi.
df["residual"] = (
    df["predicted_orders"] - df["actual_orders"]
)

df["absolute_error"] = df["residual"].abs()

df["squared_error"] = df["residual"] ** 2

df["percentage_error"] = np.where(
    df["actual_orders"] != 0,
    df["absolute_error"] / df["actual_orders"] * 100,
    np.nan
)

print("Jumlah baris:", len(df))
print("Jumlah model:", df["model"].nunique())
print("Jumlah fold:", df["outer_fold"].nunique())
print(
    "Periode evaluasi:",
    df["date"].min().date(),
    "sampai",
    df["date"].max().date()
)


# =====================================================
# 3. VALIDASI PASANGAN PREDIKSI
# =====================================================

ridge = df[df["model"] == MODELS[0]].copy()

weighted = df[df["model"] == MODELS[1]].copy()

keys = ["outer_fold", "date"]

paired = ridge[
    keys + ["actual_orders"]
].merge(
    weighted[keys + ["actual_orders"]],
    on=keys,
    how="outer",
    suffixes=("_ridge", "_weighted"),
    indicator=True,
    validate="one_to_one"
)

if not (paired["_merge"] == "both").all():
    raise ValueError("Tanggal prediksi kedua model tidak cocok.")

if not (
    paired["actual_orders_ridge"]
    == paired["actual_orders_weighted"]
).all():
    raise ValueError("Nilai aktual kedua model berbeda.")

print("Validasi pasangan prediksi: LULUS")


# =====================================================
# 4. FUNGSI PERHITUNGAN METRIK
# =====================================================

def calculate_metrics(group):

    actual = group["actual_orders"]
    predicted = group["predicted_orders"]

    residual = predicted - actual

    mae = residual.abs().mean()

    rmse = np.sqrt((residual ** 2).mean())

    nonzero = actual != 0

    if nonzero.sum() > 0:
        mape = (
            residual[nonzero].abs()
            / actual[nonzero]
        ).mean() * 100
    else:
        mape = np.nan

    return {
        "Jumlah_Prediksi": len(group),
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "Bias": residual.mean(),
        "Underprediction": (residual < 0).sum(),
        "Overprediction": (residual > 0).sum(),
        "Prediksi_Tepat": (residual == 0).sum()
    }


# =====================================================
# 5. EVALUASI KESELURUHAN
# =====================================================

print("\n========== EVALUASI KESELURUHAN ==========")

overall_results = []

for model, group in df.groupby("model"):

    metrics = calculate_metrics(group)

    overall_results.append({
        "Model": model,
        **metrics
    })

overall_df = pd.DataFrame(overall_results)

print(overall_df.round(3).to_string(index=False))


# =====================================================
# 6. EVALUASI PER OUTER FOLD
# =====================================================

print("\n========== EVALUASI PER OUTER FOLD ==========")

fold_results = []

for (model, fold), group in df.groupby(
    ["model", "outer_fold"]
):

    metrics = calculate_metrics(group)

    fold_results.append({
        "Model": model,
        "Outer_Fold": fold,
        **metrics
    })

fold_df = pd.DataFrame(fold_results)

print(fold_df.round(3).to_string(index=False))


# =====================================================
# 7. EVALUASI PER KATEGORI
# =====================================================

print("\n========== EVALUASI PER KATEGORI ==========")

category_results = []

for (model, category), group in df.groupby(
    ["model", "category"]
):

    metrics = calculate_metrics(group)

    category_results.append({
        "Model": model,
        "Kategori": category,
        **metrics
    })

category_df = pd.DataFrame(category_results)

print(category_df.round(3).to_string(index=False))


# =====================================================
# 8. MEMBANDINGKAN SELISIH METRIK
# =====================================================

ridge_metrics = overall_df[
    overall_df["Model"] == "Ridge_Baseline"
].iloc[0]

weighted_metrics = overall_df[
    overall_df["Model"] == "Weighted_Ridge_Nested"
].iloc[0]

mae_difference = (
    weighted_metrics["MAE"] - ridge_metrics["MAE"]
)

rmse_difference = (
    weighted_metrics["RMSE"] - ridge_metrics["RMSE"]
)

mape_difference = (
    weighted_metrics["MAPE"] - ridge_metrics["MAPE"]
)

print("\n========== SELISIH METRIK ==========")

print("Selisih MAE:", round(mae_difference, 3))
print("Selisih RMSE:", round(rmse_difference, 3))
print("Selisih MAPE:", round(mape_difference, 3))


# =====================================================
# 9. CATATAN KEPUTUSAN MODEL
# =====================================================

ridge_normal = category_df[
    (category_df["Model"] == "Ridge_Baseline")
    & (category_df["Kategori"] == "Pesanan Normal")
]

weighted_normal = category_df[
    (category_df["Model"] == "Weighted_Ridge_Nested")
    & (category_df["Kategori"] == "Pesanan Normal")
]

ridge_high = category_df[
    (category_df["Model"] == "Ridge_Baseline")
    & (category_df["Kategori"] == "Pesanan Tinggi")
]

weighted_high = category_df[
    (category_df["Model"] == "Weighted_Ridge_Nested")
    & (category_df["Kategori"] == "Pesanan Tinggi")
]

if any(
    x.empty
    for x in [
        ridge_normal,
        weighted_normal,
        ridge_high,
        weighted_high
    ]
):
    raise ValueError("Hasil evaluasi kategori tidak lengkap.")

ridge_normal_mae = ridge_normal.iloc[0]["MAE"]
weighted_normal_mae = weighted_normal.iloc[0]["MAE"]

ridge_high_mae = ridge_high.iloc[0]["MAE"]
weighted_high_mae = weighted_high.iloc[0]["MAE"]

fold_mae = fold_df.pivot(
    index="Outer_Fold",
    columns="Model",
    values="MAE"
)

ridge_std = fold_mae["Ridge_Baseline"].std(ddof=1)
weighted_std = fold_mae["Weighted_Ridge_Nested"].std(ddof=1)

print("\n========== KEPUTUSAN SEMENTARA ==========")

print("MAE Ridge pesanan normal:", round(ridge_normal_mae, 3))
print("MAE Weighted pesanan normal:", round(weighted_normal_mae, 3))

print("MAE Ridge pesanan tinggi:", round(ridge_high_mae, 3))
print("MAE Weighted pesanan tinggi:", round(weighted_high_mae, 3))

print("Standar deviasi MAE Ridge:", round(ridge_std, 3))
print("Standar deviasi MAE Weighted:", round(weighted_std, 3))

decision = (
    "Ridge_Baseline sebagai baseline utama; "
    "Weighted_Ridge_Nested sebagai alternatif "
    "untuk skenario permintaan tinggi."
)

print("\nRekomendasi:", decision)


# =====================================================
# 10. MENYIMPAN HASIL
# =====================================================

overall_df.to_csv(OUTPUT_METRIC, index=False)
fold_df.to_csv(OUTPUT_FOLD, index=False)
category_df.to_csv(OUTPUT_CATEGORY, index=False)

df.sort_values(
    ["date", "model"]
).to_csv(
    OUTPUT_PREDICTION,
    index=False
)


# =====================================================
# 11. MEMBUAT DOKUMENTASI
# =====================================================

report = f"""
KESIMPULAN EVALUASI MODEL 1 - LAUNDRYHUB

METODE
Nested walk-forward validation.
Jumlah outer fold: {df["outer_fold"].nunique()}
Jumlah prediksi per model: {len(ridge)}

PERIODE EVALUASI
{df["date"].min().date()} sampai {df["date"].max().date()}

HASIL KESELURUHAN

Ridge Baseline:
MAE  : {ridge_metrics["MAE"]:.3f}
RMSE : {ridge_metrics["RMSE"]:.3f}
MAPE : {ridge_metrics["MAPE"]:.3f}%
Bias : {ridge_metrics["Bias"]:.3f}

Weighted Ridge Nested:
MAE  : {weighted_metrics["MAE"]:.3f}
RMSE : {weighted_metrics["RMSE"]:.3f}
MAPE : {weighted_metrics["MAPE"]:.3f}%
Bias : {weighted_metrics["Bias"]:.3f}

PERBANDINGAN KATEGORI

Pesanan normal:
Ridge MAE: {ridge_normal_mae:.3f}
Weighted Ridge MAE: {weighted_normal_mae:.3f}

Pesanan tinggi:
Ridge MAE: {ridge_high_mae:.3f}
Weighted Ridge MAE: {weighted_high_mae:.3f}

KESTABILAN ANTAR FOLD

Standar deviasi MAE Ridge: {ridge_std:.3f}
Standar deviasi MAE Weighted Ridge: {weighted_std:.3f}

REKOMENDASI SEMENTARA

{decision}

CATATAN
Keunggulan keseluruhan Weighted Ridge relatif kecil.
Uji Wilcoxon sebelumnya tidak menunjukkan perbedaan
signifikan secara statistik (p-value 0.769475).

Evaluasi ini menggunakan data historis dan prediksi
outer test. Data sintetis dan transaksi web tidak
digunakan sebagai data evaluasi historis.

Hasil ini merupakan evaluasi model, bukan jaminan
performa pada data operasional masa depan.
"""

OUTPUT_REPORT.write_text(report, encoding="utf-8")


# =====================================================
# 12. SELESAI
# =====================================================

print("\n========== FILE BERHASIL DISIMPAN ==========")

print(OUTPUT_METRIC.name)
print(OUTPUT_FOLD.name)
print(OUTPUT_CATEGORY.name)
print(OUTPUT_PREDICTION.name)
print(OUTPUT_REPORT.name)

print("\n========== EVALUASI AKHIR SELESAI ==========")
