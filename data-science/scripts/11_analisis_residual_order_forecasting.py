
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =====================================================
# 1. PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    BASE_DIR / "results" / "prediksi_underprediction.csv"
)

RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. MEMBACA HASIL PREDIKSI
# =====================================================

df = pd.read_csv(INPUT_PATH)

df["date"] = pd.to_datetime(df["date"])

print("========== INFORMASI DATA ==========")
print("Jumlah data testing:", len(df))
print("Periode:", df["date"].min(), "sampai", df["date"].max())


# =====================================================
# 3. DAFTAR MODEL
# =====================================================

kolom_model = [
    "Random_Forest_raw",
    "Random_Forest_corrected",
    "Ridge_Regression_raw",
    "Ridge_Regression_corrected",
    "Seasonal_Naive"
]


# =====================================================
# 4. MENGHITUNG RESIDUAL
# =====================================================

# Residual positif = prediksi terlalu rendah.
# Residual negatif = prediksi terlalu tinggi.

for kolom in kolom_model:

    df[f"residual_{kolom}"] = (
        df["aktual"] - df[kolom]
    )

    df[f"absolute_error_{kolom}"] = (
        df[f"residual_{kolom}"].abs()
    )


# =====================================================
# 5. RINGKASAN PERFORMA
# =====================================================

hasil = []

print("\n========== RINGKASAN PERFORMA ==========")

for kolom in kolom_model:

    aktual = df["aktual"]
    prediksi = df[kolom]

    residual = aktual - prediksi

    mae = mean_absolute_error(aktual, prediksi)

    rmse = np.sqrt(
        mean_squared_error(aktual, prediksi)
    )

    bias = residual.mean()

    under = (residual > 0).sum()
    over = (residual < 0).sum()
    tepat = (residual == 0).sum()

    hasil.append({
        "Model": kolom,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "Bias": round(bias, 3),
        "Underprediction": under,
        "Overprediction": over,
        "Prediksi_Tepat": tepat
    })

    print(f"\n{kolom}")
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("Bias:", round(bias, 3))
    print("Underprediction:", under)
    print("Overprediction:", over)
    print("Prediksi tepat:", tepat)


df_ringkasan = pd.DataFrame(hasil)


# =====================================================
# 6. MEMISAHKAN HARI PESANAN TINGGI DAN NORMAL
# =====================================================

# Batas 20 pesanan digunakan sebagai kategori
# deskriptif berdasarkan analisis sebelumnya.

batas_pesanan_tinggi = 20

df["kategori_pesanan"] = np.where(
    df["aktual"] >= batas_pesanan_tinggi,
    "Pesanan Tinggi",
    "Pesanan Normal"
)

print("\n========== JUMLAH HARI PER KATEGORI ==========")

print(
    df["kategori_pesanan"].value_counts()
)


# =====================================================
# 7. EVALUASI BERDASARKAN KATEGORI
# =====================================================

hasil_kategori = []

print("\n========== EVALUASI BERDASARKAN KATEGORI ==========")

for kategori in [
    "Pesanan Normal",
    "Pesanan Tinggi"
]:

    subset = df[
        df["kategori_pesanan"] == kategori
    ]

    if len(subset) == 0:
        continue

    print(f"\n{kategori}")
    print("Jumlah hari:", len(subset))

    for kolom in kolom_model:

        aktual = subset["aktual"]
        prediksi = subset[kolom]

        mae = mean_absolute_error(
            aktual,
            prediksi
        )

        rmse = np.sqrt(
            mean_squared_error(
                aktual,
                prediksi
            )
        )

        hasil_kategori.append({
            "Kategori": kategori,
            "Model": kolom,
            "Jumlah_Hari": len(subset),
            "MAE": round(mae, 3),
            "RMSE": round(rmse, 3)
        })

        print(
            f"{kolom} | "
            f"MAE: {mae:.3f} | "
            f"RMSE: {rmse:.3f}"
        )


# =====================================================
# 8. TANGGAL DENGAN KESALAHAN TERBESAR
# =====================================================

print("\n========== 10 KESALAHAN TERBESAR RIDGE ==========")

kolom_error = "absolute_error_Ridge_Regression_corrected"

kolom_tampil = [
    "date",
    "aktual",
    "Ridge_Regression_corrected",
    "residual_Ridge_Regression_corrected",
    kolom_error,
    "kategori_pesanan"
]

terbesar = df.sort_values(
    by=kolom_error,
    ascending=False
).head(10)

print(
    terbesar[kolom_tampil].to_string(index=False)
)


# =====================================================
# 9. PERBANDINGAN PADA HARI PESANAN TINGGI
# =====================================================

print("\n========== UNDERPREDICTION HARI PESANAN TINGGI ==========")

subset_tinggi = df[
    df["kategori_pesanan"] == "Pesanan Tinggi"
]

for kolom in kolom_model:

    residual = (
        subset_tinggi["aktual"] -
        subset_tinggi[kolom]
    )

    jumlah_under = (residual > 0).sum()

    print(
        f"{kolom}: "
        f"{jumlah_under} dari {len(subset_tinggi)} hari"
    )


# =====================================================
# 10. MENYIMPAN HASIL
# =====================================================

df_ringkasan.to_csv(
    RESULT_DIR / "ringkasan_residual_order_forecasting.csv",
    index=False
)

pd.DataFrame(hasil_kategori).to_csv(
    RESULT_DIR / "evaluasi_kategori_pesanan.csv",
    index=False
)

df.to_csv(
    RESULT_DIR / "detail_residual_order_forecasting.csv",
    index=False
)


print("\n========== PROSES SELESAI ==========")
print("Seluruh hasil analisis berhasil disimpan.")
print("Lokasi:", RESULT_DIR)
