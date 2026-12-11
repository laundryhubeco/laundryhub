
import pandas as pd
import numpy as np
from pathlib import Path


# =====================================================
# 1. KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = BASE_DIR / "results"

INPUT_PATH = RESULT_DIR / "hasil_nested_walk_forward.csv"

OUTPUT_DETAIL = RESULT_DIR / "analisis_residual_detail.csv"
OUTPUT_MODEL = RESULT_DIR / "analisis_residual_model.csv"
OUTPUT_WEEKDAY = RESULT_DIR / "analisis_residual_hari.csv"
OUTPUT_CATEGORY = RESULT_DIR / "analisis_residual_kategori.csv"
OUTPUT_FOLD = RESULT_DIR / "analisis_residual_fold.csv"
OUTPUT_LAG = RESULT_DIR / "analisis_residual_autokorelasi.csv"


print("=" * 65)
print("ANALISIS RESIDUAL DAN POLA KESALAHAN MODEL")
print("=" * 65)


# =====================================================
# 2. MEMBACA DATA
# =====================================================

df = pd.read_csv(INPUT_PATH, parse_dates=["date"])

required_columns = [
    "outer_fold",
    "date",
    "actual_orders",
    "predicted_orders",
    "abs_error",
    "model",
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

models = [
    "Ridge_Baseline",
    "Weighted_Ridge_Nested"
]

df = df[df["model"].isin(models)].copy()

if df.empty:
    raise ValueError("Data model tidak ditemukan.")

print("Jumlah baris:", len(df))
print("Jumlah model:", df["model"].nunique())
print("Periode:", df["date"].min().date(),
      "sampai", df["date"].max().date())


# =====================================================
# 3. MEMBUAT RESIDUAL
# =====================================================

# Residual positif = prediksi terlalu rendah.
# Residual negatif = prediksi terlalu tinggi.

df["residual"] = (
    df["actual_orders"] - df["predicted_orders"]
)

df["absolute_error"] = df["residual"].abs()

df["squared_error"] = df["residual"] ** 2

df["percentage_error"] = np.where(
    df["actual_orders"] != 0,
    df["absolute_error"] / df["actual_orders"] * 100,
    np.nan
)

df["error_direction"] = np.select(
    [
        df["residual"] > 0,
        df["residual"] < 0
    ],
    [
        "Underprediction",
        "Overprediction"
    ],
    default="Tepat"
)

weekday_mapping = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu"
}

df["day_of_week"] = df["date"].dt.dayofweek.map(
    weekday_mapping
)

df["weekday_number"] = df["date"].dt.dayofweek


# =====================================================
# 4. RINGKASAN PER MODEL
# =====================================================

print("\n========== RINGKASAN RESIDUAL PER MODEL ==========")

model_results = []

for model, group in df.groupby("model"):

    residual = group["residual"]

    underprediction = (residual > 0).sum()
    overprediction = (residual < 0).sum()
    exact = (residual == 0).sum()

    model_results.append({
        "Model": model,
        "Jumlah_Prediksi": len(group),
        "MAE": group["absolute_error"].mean(),
        "RMSE": np.sqrt(group["squared_error"].mean()),
        "MAPE": group["percentage_error"].mean(),
        "Mean_Residual": residual.mean(),
        "Mean_Absolute_Residual": residual.abs().mean(),
        "Underprediction": underprediction,
        "Overprediction": overprediction,
        "Tepat": exact,
        "Persentase_Underprediction":
            underprediction / len(group) * 100,
        "Persentase_Overprediction":
            overprediction / len(group) * 100
    })

model_df = pd.DataFrame(model_results)

print(model_df.round(3).to_string(index=False))


# =====================================================
# 5. ANALISIS BERDASARKAN HARI
# =====================================================

print("\n========== RESIDUAL BERDASARKAN HARI ==========")

weekday_results = []

for (model, day), group in df.groupby(
    ["model", "day_of_week"],
    sort=False
):

    weekday_results.append({
        "Model": model,
        "Hari": day,
        "Jumlah_Prediksi": len(group),
        "MAE": group["absolute_error"].mean(),
        "Mean_Residual": group["residual"].mean(),
        "Underprediction": (group["residual"] > 0).sum(),
        "Overprediction": (group["residual"] < 0).sum()
    })

weekday_df = pd.DataFrame(weekday_results)

weekday_order = [
    "Senin", "Selasa", "Rabu", "Kamis",
    "Jumat", "Sabtu", "Minggu"
]

weekday_df["Hari"] = pd.Categorical(
    weekday_df["Hari"],
    categories=weekday_order,
    ordered=True
)

weekday_df = weekday_df.sort_values(
    ["Model", "Hari"]
)

print(weekday_df.round(3).to_string(index=False))


# =====================================================
# 6. ANALISIS BERDASARKAN KATEGORI
# =====================================================

print("\n========== RESIDUAL BERDASARKAN KATEGORI ==========")

category_results = []

for (model, category), group in df.groupby(
    ["model", "category"]
):

    category_results.append({
        "Model": model,
        "Kategori": category,
        "Jumlah_Prediksi": len(group),
        "MAE": group["absolute_error"].mean(),
        "RMSE": np.sqrt(group["squared_error"].mean()),
        "Mean_Residual": group["residual"].mean(),
        "Underprediction": (group["residual"] > 0).sum(),
        "Overprediction": (group["residual"] < 0).sum()
    })

category_df = pd.DataFrame(category_results)

print(category_df.round(3).to_string(index=False))


# =====================================================
# 7. ANALISIS BERDASARKAN OUTER FOLD
# =====================================================

print("\n========== RESIDUAL BERDASARKAN OUTER FOLD ==========")

fold_results = []

for (model, fold), group in df.groupby(
    ["model", "outer_fold"]
):

    fold_results.append({
        "Model": model,
        "Outer_Fold": fold,
        "Jumlah_Prediksi": len(group),
        "MAE": group["absolute_error"].mean(),
        "RMSE": np.sqrt(group["squared_error"].mean()),
        "Mean_Residual": group["residual"].mean(),
        "Underprediction": (group["residual"] > 0).sum(),
        "Overprediction": (group["residual"] < 0).sum()
    })

fold_df = pd.DataFrame(fold_results)

print(fold_df.round(3).to_string(index=False))


# =====================================================
# 8. AUTOKORELASI RESIDUAL LAG 1
# =====================================================

print("\n========== AUTOKORELASI RESIDUAL LAG 1 ==========")

lag_results = []

for model, group in df.groupby("model"):

    group = group.sort_values("date").copy()

    # Perhitungan dalam setiap outer fold agar
    # tidak membandingkan residual lintas batas fold.

    correlations = []

    for fold, fold_group in group.groupby("outer_fold"):

        fold_group = fold_group.sort_values("date")

        correlation = fold_group["residual"].autocorr(
            lag=1
        )

        if pd.notna(correlation):
            correlations.append(correlation)

    mean_correlation = (
        np.mean(correlations)
        if correlations
        else np.nan
    )

    lag_results.append({
        "Model": model,
        "Korelasi_Residual_Lag1_Rata_Rata": mean_correlation,
        "Jumlah_Fold_Dianalisis": len(correlations)
    })

lag_df = pd.DataFrame(lag_results)

print(lag_df.round(3).to_string(index=False))


# =====================================================
# 9. MENAMPILKAN 10 KESALAHAN TERBESAR
# =====================================================

print("\n========== 10 KESALAHAN TERBESAR ==========")

largest_errors = df.sort_values(
    "absolute_error",
    ascending=False
).groupby("model").head(10)

largest_errors = largest_errors[
    [
        "model",
        "date",
        "actual_orders",
        "predicted_orders",
        "residual",
        "absolute_error",
        "category",
        "error_direction"
    ]
]

print(largest_errors.round(3).to_string(index=False))


# =====================================================
# 10. MENYIMPAN HASIL
# =====================================================

df.to_csv(OUTPUT_DETAIL, index=False)
model_df.to_csv(OUTPUT_MODEL, index=False)
weekday_df.to_csv(OUTPUT_WEEKDAY, index=False)
category_df.to_csv(OUTPUT_CATEGORY, index=False)
fold_df.to_csv(OUTPUT_FOLD, index=False)
lag_df.to_csv(OUTPUT_LAG, index=False)


print("\n========== FILE BERHASIL DISIMPAN ==========")

print(OUTPUT_DETAIL.name)
print(OUTPUT_MODEL.name)
print(OUTPUT_WEEKDAY.name)
print(OUTPUT_CATEGORY.name)
print(OUTPUT_FOLD.name)
print(OUTPUT_LAG.name)

print("\n========== ANALISIS RESIDUAL SELESAI ==========")
