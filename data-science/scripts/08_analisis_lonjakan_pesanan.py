
# ==================================================
# MODEL 1 - ANALISIS POLA LONJAKAN PESANAN
# Order Forecasting - LaundryHub
# ==================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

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
print("Jumlah kolom:", len(df.columns))

# ==================================================
# 3. PEMERIKSAAN DATA
# ==================================================

print("\n========== PEMERIKSAAN DATA ==========")

print("Missing value:")
print(df.isnull().sum().to_string())

print("\nJumlah tanggal duplikat:", df["date"].duplicated().sum())

print("\nStatistik jumlah pesanan:")
print(df["total_orders"].describe().round(2).to_string())

# ==================================================
# 4. FEATURE ENGINEERING UNTUK ANALISIS
# ==================================================

df["day_name"] = df["date"].dt.day_name()

df["month_name"] = df["date"].dt.month_name()

df["day_of_month"] = df["date"].dt.day

df["trend"] = np.arange(len(df))

# Rata-rata tujuh hari sebelumnya
df["rolling_mean_7"] = (
    df["total_orders"]
    .shift(1)
    .rolling(window=7)
    .mean()
)

# Selisih pesanan aktual dengan rata-rata sebelumnya
df["selisih_rolling"] = (
    df["total_orders"] - df["rolling_mean_7"]
)

# Persentase kenaikan terhadap rata-rata sebelumnya
df["persentase_kenaikan"] = (
    df["selisih_rolling"]
    / df["rolling_mean_7"].replace(0, np.nan)
) * 100

# ==================================================
# 5. PEMBAGIAN PERIODE TRAINING DAN TESTING
# ==================================================

data = df.dropna(
    subset=[
        "day_of_week",
        "is_weekend",
        "is_month_start",
        "month",
        "is_holiday_closed",
        "is_pre_lebaran",
        "rolling_mean_7"
    ]
).copy()

split_index = int(len(data) * 0.8)

data["periode"] = np.where(
    np.arange(len(data)) < split_index,
    "Training",
    "Testing"
)

# ==================================================
# 6. ANALISIS POLA HARI
# ==================================================

print("\n========== ANALISIS BERDASARKAN HARI ==========")

urutan_hari = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

analisis_hari = (
    df.groupby("day_name")["total_orders"]
    .agg(
        jumlah_hari="count",
        rata_rata="mean",
        median="median",
        minimum="min",
        maksimum="max"
    )
    .reindex(urutan_hari)
    .round(2)
)

print(analisis_hari.to_string())

analisis_hari.to_csv(
    RESULT_DIR / "analisis_pesanan_per_hari.csv"
)

# ==================================================
# 7. ANALISIS POLA BULAN
# ==================================================

print("\n========== ANALISIS BERDASARKAN BULAN ==========")

urutan_bulan = list(range(1, 13))

analisis_bulan = (
    df.groupby("month")["total_orders"]
    .agg(
        jumlah_hari="count",
        rata_rata="mean",
        median="median",
        minimum="min",
        maksimum="max"
    )
    .reindex(urutan_bulan)
    .round(2)
)

print(analisis_bulan.to_string())

analisis_bulan.to_csv(
    RESULT_DIR / "analisis_pesanan_per_bulan.csv"
)

# ==================================================
# 8. ANALISIS TRAINING DAN TESTING
# ==================================================

print("\n========== PERBANDINGAN TRAINING DAN TESTING ==========")

analisis_periode = (
    data.groupby("periode")["total_orders"]
    .agg(
        jumlah_data="count",
        rata_rata="mean",
        median="median",
        standar_deviasi="std",
        minimum="min",
        maksimum="max"
    )
    .round(2)
)

print(analisis_periode.to_string())

# ==================================================
# 9. IDENTIFIKASI LONJAKAN PESANAN
# ==================================================

print("\n========== IDENTIFIKASI LONJAKAN PESANAN ==========")

# Ambang batas persentil ke-90
batas_p90 = df["total_orders"].quantile(0.90)

# Ambang batas IQR
q1 = df["total_orders"].quantile(0.25)
q3 = df["total_orders"].quantile(0.75)

iqr = q3 - q1

batas_iqr = q3 + (1.5 * iqr)

# Identifikasi lonjakan berdasarkan rolling mean
df["lonjakan_rolling"] = (
    (df["total_orders"] >= df["rolling_mean_7"] * 1.5)
    & (df["selisih_rolling"] >= 5)
)

# Identifikasi pesanan tinggi berdasarkan persentil
df["pesanan_tinggi"] = df["total_orders"] >= batas_p90

print("Persentil 90:", round(batas_p90, 2))
print("Batas atas IQR:", round(batas_iqr, 2))

print(
    "Jumlah hari dengan pesanan tinggi:",
    df["pesanan_tinggi"].sum()
)

print(
    "Jumlah hari dengan lonjakan terhadap rolling mean:",
    df["lonjakan_rolling"].sum()
)

# ==================================================
# 10. MENAMPILKAN TANGGAL LONJAKAN
# ==================================================

print("\n========== DAFTAR TANGGAL LONJAKAN ==========")

kolom_lonjakan = [
    "date",
    "total_orders",
    "day_name",
    "month",
    "is_weekend",
    "is_month_start",
    "is_holiday_closed",
    "is_pre_lebaran",
    "rolling_mean_7",
    "selisih_rolling",
    "persentase_kenaikan"
]

lonjakan = df[
    df["lonjakan_rolling"]
][kolom_lonjakan].copy()

lonjakan = lonjakan.sort_values(
    "total_orders",
    ascending=False
)

print(lonjakan.round(2).to_string(index=False))

lonjakan.to_csv(
    RESULT_DIR / "daftar_lonjakan_pesanan.csv",
    index=False
)

# ==================================================
# 11. ANALISIS FITUR KALENDER
# ==================================================

print("\n========== ANALISIS FITUR KALENDER ==========")

fitur_kalender = [
    "is_weekend",
    "is_month_start",
    "is_holiday_closed",
    "is_pre_lebaran"
]

for fitur in fitur_kalender:

    hasil = (
        df.groupby(fitur)["total_orders"]
        .agg(
            jumlah_hari="count",
            rata_rata="mean",
            median="median"
        )
        .round(2)
    )

    print(f"\n{fitur.upper()}")
    print(hasil.to_string())

# ==================================================
# 12. ANALISIS KORELASI FITUR
# ==================================================

print("\n========== KORELASI FITUR DENGAN TOTAL PESANAN ==========")

fitur_korelasi = [
    "day_of_week",
    "is_weekend",
    "is_month_start",
    "month",
    "is_holiday_closed",
    "is_pre_lebaran",
    "total_orders"
]

korelasi = (
    df[fitur_korelasi]
    .corr()["total_orders"]
    .drop("total_orders")
    .sort_values(ascending=False)
)

print(korelasi.round(3).to_string())

korelasi.to_csv(
    RESULT_DIR / "korelasi_fitur_pesanan.csv"
)

# ==================================================
# 13. VISUALISASI TREN PESANAN HARIAN
# ==================================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["date"],
    df["total_orders"],
    label="Pesanan Aktual"
)

plt.axhline(
    batas_p90,
    linestyle="--",
    label="Batas Persentil 90"
)

plt.scatter(
    df.loc[df["lonjakan_rolling"], "date"],
    df.loc[df["lonjakan_rolling"], "total_orders"],
    label="Lonjakan Pesanan"
)

plt.title("Tren Pesanan Harian LaundryHub")
plt.xlabel("Tanggal")
plt.ylabel("Jumlah Pesanan")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "tren_pesanan_harian.png",
    dpi=300
)

plt.close()

# ==================================================
# 14. VISUALISASI RATA-RATA PESANAN PER HARI
# ==================================================

plt.figure(figsize=(10, 5))

plt.bar(
    analisis_hari.index,
    analisis_hari["rata_rata"]
)

plt.title("Rata-rata Pesanan Berdasarkan Hari")
plt.xlabel("Hari")
plt.ylabel("Rata-rata Pesanan")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "rata_rata_pesanan_per_hari.png",
    dpi=300
)

plt.close()

# ==================================================
# 15. VISUALISASI RATA-RATA PESANAN PER BULAN
# ==================================================

plt.figure(figsize=(10, 5))

plt.bar(
    analisis_bulan.index,
    analisis_bulan["rata_rata"]
)

plt.title("Rata-rata Pesanan Berdasarkan Bulan")
plt.xlabel("Bulan")
plt.ylabel("Rata-rata Pesanan")
plt.xticks(urutan_bulan)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "rata_rata_pesanan_per_bulan.png",
    dpi=300
)

plt.close()

# ==================================================
# 16. VISUALISASI TRAINING DAN TESTING
# ==================================================

plt.figure(figsize=(12, 5))

for periode in ["Training", "Testing"]:

    subset = data[data["periode"] == periode]

    plt.plot(
        subset["date"],
        subset["total_orders"],
        label=periode
    )

plt.title("Perbandingan Pola Pesanan Training dan Testing")
plt.xlabel("Tanggal")
plt.ylabel("Jumlah Pesanan")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "pola_training_testing.png",
    dpi=300
)

plt.close()

# ==================================================
# 17. RINGKASAN HASIL
# ==================================================

print("\n========== RINGKASAN ANALISIS ==========")

print(
    "Hari dengan rata-rata pesanan tertinggi:",
    analisis_hari["rata_rata"].idxmax()
)

print(
    "Rata-rata pesanan tertinggi:",
    analisis_hari["rata_rata"].max()
)

print(
    "Bulan dengan rata-rata pesanan tertinggi:",
    analisis_bulan["rata_rata"].idxmax()
)

print(
    "Rata-rata pesanan tertinggi per bulan:",
    analisis_bulan["rata_rata"].max()
)

print(
    "Jumlah lonjakan berdasarkan rolling mean:",
    len(lonjakan)
)

print("\n========== PROSES ANALISIS SELESAI ==========")

print("Hasil analisis tersimpan di:", RESULT_DIR)
print("Grafik tersimpan di:", FIGURE_DIR)
