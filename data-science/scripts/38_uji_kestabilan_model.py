
import pandas as pd
import numpy as np
from pathlib import Path


# =====================================================
# 1. KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = BASE_DIR / "results"

INPUT_PATH = RESULT_DIR / "hasil_nested_walk_forward.csv"

OUTPUT_WEIGHT = RESULT_DIR / "kestabilan_bobot_nested.csv"
OUTPUT_FOLD = RESULT_DIR / "kestabilan_per_fold.csv"
OUTPUT_LOFO = RESULT_DIR / "sensitivitas_leave_one_fold_out.csv"
OUTPUT_CATEGORY = RESULT_DIR / "kestabilan_per_kategori.csv"

MODELS = [
    "Ridge_Baseline",
    "Weighted_Ridge_Nested"
]

print("=" * 65)
print("UJI KESTABILAN DAN SENSITIVITAS MODEL")
print("=" * 65)


# =====================================================
# 2. MEMBACA DATA
# =====================================================

df = pd.read_csv(INPUT_PATH, parse_dates=["date"])

required = [
    "outer_fold",
    "date",
    "actual_orders",
    "predicted_orders",
    "model",
    "category"
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Kolom tidak ditemukan: {missing}")

df = df[df["model"].isin(MODELS)].copy()

if df.empty:
    raise ValueError("Data model tidak ditemukan.")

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
print("Jumlah fold:", df["outer_fold"].nunique())
print("Jumlah model:", df["model"].nunique())


# =====================================================
# 3. FUNGSI EVALUASI
# =====================================================

def calculate_metrics(data):

    actual = data["actual_orders"]
    predicted = data["predicted_orders"]

    residual = predicted - actual

    mae = np.mean(np.abs(residual))

    rmse = np.sqrt(np.mean(residual ** 2))

    nonzero = actual != 0

    if nonzero.sum() > 0:
        mape = (
            np.abs(residual[nonzero] / actual[nonzero])
            .mean() * 100
        )
    else:
        mape = np.nan

    bias = residual.mean()

    return {
        "Jumlah_Prediksi": len(data),
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "Bias": bias
    }


# =====================================================
# 4. PEMERIKSAAN BOBOT NESTED VALIDATION
# =====================================================

print("\n========== PEMILIHAN BOBOT ==========")

weighted = df[
    df["model"] == "Weighted_Ridge_Nested"
].copy()

if "weight_high" not in weighted.columns:
    raise ValueError(
        "Kolom weight_high tidak ditemukan pada hasil nested validation."
    )

weight_results = []

for fold, group in weighted.groupby("outer_fold"):

    weights = group["weight_high"].dropna().unique()

    if len(weights) != 1:
        raise ValueError(
            f"Bobot pada fold {fold} tidak konsisten: {weights}"
        )

    metrics = calculate_metrics(group)

    weight_results.append({
        "Outer_Fold": fold,
        "Bobot_Terpilih": weights[0],
        **metrics
    })

weight_df = pd.DataFrame(weight_results)

print(weight_df.round(3).to_string(index=False))


# =====================================================
# 5. EVALUASI PER OUTER FOLD
# =====================================================

print("\n========== KESTABILAN PER OUTER FOLD ==========")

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
# 6. SENSITIVITAS LEAVE-ONE-FOLD-OUT
# =====================================================

print("\n========== SENSITIVITAS LEAVE-ONE-FOLD-OUT ==========")

folds = sorted(df["outer_fold"].unique())

lofo_results = []

# Evaluasi menggunakan seluruh fold.
for omitted_fold in ["Tidak ada"] + folds:

    if omitted_fold == "Tidak ada":
        subset = df.copy()
    else:
        subset = df[
            df["outer_fold"] != omitted_fold
        ].copy()

    for model in MODELS:

        model_data = subset[
            subset["model"] == model
        ]

        metrics = calculate_metrics(model_data)

        lofo_results.append({
            "Fold_Dihilangkan": omitted_fold,
            "Model": model,
            **metrics
        })

lofo_df = pd.DataFrame(lofo_results)

print(lofo_df.round(3).to_string(index=False))


# =====================================================
# 7. ANALISIS PER KATEGORI
# =====================================================

print("\n========== KESTABILAN PER KATEGORI ==========")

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
# 8. RINGKASAN VARIASI MAE ANTAR FOLD
# =====================================================

print("\n========== VARIASI MAE ANTAR FOLD ==========")

stability_results = []

for model, group in fold_df.groupby("Model"):

    stability_results.append({
        "Model": model,
        "Rata_Rata_MAE": group["MAE"].mean(),
        "Standar_Deviasi_MAE": group["MAE"].std(ddof=1),
        "MAE_Terendah": group["MAE"].min(),
        "MAE_Tertinggi": group["MAE"].max(),
        "Rentang_MAE": group["MAE"].max() - group["MAE"].min()
    })

stability_df = pd.DataFrame(stability_results)

print(stability_df.round(3).to_string(index=False))


# =====================================================
# 9. MENYIMPAN HASIL
# =====================================================

weight_df.to_csv(OUTPUT_WEIGHT, index=False)
fold_df.to_csv(OUTPUT_FOLD, index=False)
lofo_df.to_csv(OUTPUT_LOFO, index=False)
category_df.to_csv(OUTPUT_CATEGORY, index=False)

print("\n========== FILE BERHASIL DISIMPAN ==========")

print(OUTPUT_WEIGHT.name)
print(OUTPUT_FOLD.name)
print(OUTPUT_LOFO.name)
print(OUTPUT_CATEGORY.name)

print("\n========== UJI KESTABILAN SELESAI ==========")
