
import pandas as pd
import numpy as np

from pathlib import Path


# =====================================================
# 1. PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = BASE_DIR / "results"

DATA_PATH = BASE_DIR / "dataset" / "daily_orders.csv"
PREDICTION_PATH = RESULT_DIR / "prediksi_underprediction.csv"


# =====================================================
# 2. MEMBACA DATA
# =====================================================

data = pd.read_csv(DATA_PATH)
pred = pd.read_csv(PREDICTION_PATH)

data["date"] = pd.to_datetime(data["date"])
pred["date"] = pd.to_datetime(pred["date"])

df = pred.merge(
    data,
    on="date",
    how="left",
    suffixes=("", "_data")
)

df = df.sort_values("date").reset_index(drop=True)

print("========== INFORMASI DATA ==========")
print("Jumlah data:", len(df))
print("Periode:", df["date"].min(), "sampai", df["date"].max())


# =====================================================
# 3. FEATURE ANALYSIS
# =====================================================

df["nama_hari"] = df["date"].dt.day_name()
df["bulan"] = df["date"].dt.month

df["rolling_mean_7"] = (
    data.set_index("date")["total_orders"]
    .shift(1)
    .rolling(7)
    .mean()
    .reindex(df["date"])
    .to_numpy()
)

df["residual_ridge"] = (
    df["aktual"] - df["Ridge_Regression_corrected"]
)

df["residual_rf"] = (
    df["aktual"] - df["Random_Forest_corrected"]
)

df["error_ridge"] = df["residual_ridge"].abs()
df["error_rf"] = df["residual_rf"].abs()

df["kategori"] = np.where(
    df["aktual"] >= 20,
    "Pesanan Tinggi",
    "Pesanan Normal"
)


# =====================================================
# 4. FUNGSI RINGKASAN
# =====================================================

def ringkasan(data, kelompok, nama):

    hasil = data.groupby(kelompok).agg(
        jumlah_hari=("aktual", "size"),
        rata_rata_aktual=("aktual", "mean"),
        MAE_Ridge=("error_ridge", "mean"),
        Bias_Ridge=("residual_ridge", "mean"),
        MAE_RF=("error_rf", "mean"),
        Bias_RF=("residual_rf", "mean")
    ).reset_index()

    hasil = hasil.round(2)

    print(f"\n========== {nama} ==========")
    print(hasil.to_string(index=False))

    return hasil


# =====================================================
# 5. ANALISIS BERDASARKAN HARI
# =====================================================

hasil_hari = ringkasan(
    df,
    "nama_hari",
    "ANALISIS BERDASARKAN HARI"
)


# =====================================================
# 6. ANALISIS BERDASARKAN AKHIR PEKAN
# =====================================================

hasil_weekend = ringkasan(
    df,
    "is_weekend",
    "ANALISIS BERDASARKAN WEEKEND"
)


# =====================================================
# 7. ANALISIS BERDASARKAN BULAN
# =====================================================

hasil_bulan = ringkasan(
    df,
    "bulan",
    "ANALISIS BERDASARKAN BULAN"
)


# =====================================================
# 8. ANALISIS BERDASARKAN KONDISI HISTORIS
# =====================================================

df["kondisi_historis"] = np.where(
    df["rolling_mean_7"] >= df["rolling_mean_7"].median(),
    "Rata-rata Historis Tinggi",
    "Rata-rata Historis Rendah"
)

hasil_historis = ringkasan(
    df,
    "kondisi_historis",
    "ANALISIS KONDISI HISTORIS 7 HARI"
)


# =====================================================
# 9. ANALISIS BERDASARKAN KATEGORI PESANAN
# =====================================================

hasil_kategori = ringkasan(
    df,
    "kategori",
    "ANALISIS KATEGORI PESANAN"
)


# =====================================================
# 10. KORELASI PREDIKSI DAN AKTUAL
# =====================================================

print("\n========== KORELASI ==========")

print(
    "Korelasi aktual dan prediksi Ridge:",
    round(
        df["aktual"].corr(df["Ridge_Regression_corrected"]),
        3
    )
)

print(
    "Korelasi aktual dan prediksi RF:",
    round(
        df["aktual"].corr(df["Random_Forest_corrected"]),
        3
    )
)


# =====================================================
# 11. MENYIMPAN HASIL
# =====================================================

hasil_hari.to_csv(
    RESULT_DIR / "analisis_kesalahan_per_hari.csv",
    index=False
)

hasil_weekend.to_csv(
    RESULT_DIR / "analisis_kesalahan_weekend.csv",
    index=False
)

hasil_bulan.to_csv(
    RESULT_DIR / "analisis_kesalahan_bulan.csv",
    index=False
)

hasil_historis.to_csv(
    RESULT_DIR / "analisis_kesalahan_historis.csv",
    index=False
)

hasil_kategori.to_csv(
    RESULT_DIR / "analisis_kesalahan_kategori.csv",
    index=False
)

print("\n========== PROSES SELESAI ==========")
print("Seluruh hasil analisis berhasil disimpan.")
print("Lokasi:", RESULT_DIR)