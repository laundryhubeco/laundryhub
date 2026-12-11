
from pathlib import Path

import pandas as pd


# =========================================================
# 1. KONFIGURASI
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / "dataset" / "daily_orders_supabase_final.csv"

EXPECTED_SOURCES = [
    "real_orders",
    "web_orders",
    "synthetic_orders"
]

REQUIRED_COLUMNS = [
    "date",
    "total_orders",
    "total_revenue",
    "total_kg",
    "active_customers",
    "real_orders",
    "web_orders",
    "synthetic_orders",
    "real_revenue",
    "web_revenue",
    "synthetic_revenue",
    "real_kg",
    "web_kg",
    "synthetic_kg"
]


# =========================================================
# 2. MEMBACA DATASET
# =========================================================

df = pd.read_csv(
    DATASET_PATH,
    parse_dates=["date"]
)

print("=" * 60)
print("AUDIT DATASET FORECASTING LAUNDRYHUB")
print("=" * 60)


# =========================================================
# 3. INFORMASI DATASET
# =========================================================

print("\n1. INFORMASI DATASET")

print("Jumlah baris :", len(df))
print(
    "Periode      :",
    df["date"].min().date(),
    "sampai",
    df["date"].max().date()
)
print("Jumlah kolom :", len(df.columns))

print("\nDaftar kolom:")
print(df.columns.tolist())


# =========================================================
# 4. VALIDASI STRUKTUR KOLOM
# =========================================================

print("\n2. VALIDASI STRUKTUR KOLOM")

missing_columns = [
    col for col in REQUIRED_COLUMNS
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Kolom wajib tidak ditemukan: {missing_columns}"
    )

print("Semua kolom wajib tersedia.")


# =========================================================
# 5. CEK MISSING VALUE
# =========================================================

print("\n3. CEK MISSING VALUE")

missing_values = df.isnull().sum()

print(missing_values)

if missing_values.sum() > 0:
    print("\nPERINGATAN: Terdapat missing value.")
else:
    print("Tidak terdapat missing value.")


# =========================================================
# 6. PEMERIKSAAN DUPLIKASI TANGGAL
# =========================================================

print("\n4. CEK DUPLIKASI TANGGAL")

duplicate_dates = df["date"].duplicated().sum()

print("Tanggal duplikat:", duplicate_dates)

if duplicate_dates > 0:
    raise ValueError("Terdapat tanggal duplikat.")


# =========================================================
# 7. PEMERIKSAAN KELENGKAPAN KALENDER
# =========================================================

print("\n5. CEK KELENGKAPAN TANGGAL")

expected_dates = pd.date_range(
    start=df["date"].min(),
    end=df["date"].max(),
    freq="D"
)

missing_dates = expected_dates.difference(df["date"])

print("Jumlah tanggal seharusnya:", len(expected_dates))
print("Jumlah tanggal tersedia  :", len(df))
print("Tanggal yang hilang      :", len(missing_dates))

if len(missing_dates) > 0:
    print("Daftar tanggal hilang:")
    print(missing_dates)
    raise ValueError("Terdapat tanggal yang hilang.")

print("Kalender harian lengkap.")


# =========================================================
# 8. RINGKASAN SUMBER DATA
# =========================================================

print("\n6. RINGKASAN SUMBER DATA")

source_summary = pd.DataFrame({
    "sumber": [
        "Historical",
        "Web",
        "Synthetic"
    ],
    "jumlah_pesanan": [
        df["real_orders"].sum(),
        df["web_orders"].sum(),
        df["synthetic_orders"].sum()
    ],
    "pendapatan": [
        df["real_revenue"].sum(),
        df["web_revenue"].sum(),
        df["synthetic_revenue"].sum()
    ],
    "berat_kg": [
        df["real_kg"].sum(),
        df["web_kg"].sum(),
        df["synthetic_kg"].sum()
    ]
})

print(source_summary.to_string(index=False))

print("\nTotal seluruh pesanan:", df["total_orders"].sum())
print("Total seluruh pendapatan:", df["total_revenue"].sum())
print("Total seluruh berat kg:", df["total_kg"].sum())


# =========================================================
# 9. PEMBAGIAN PERIODE
# =========================================================

print("\n7. PEMBAGIAN PERIODE")

historical = df[
    df["real_orders"] > 0
]

synthetic = df[
    df["synthetic_orders"] > 0
]

web = df[
    df["web_orders"] > 0
]

print("\nHISTORICAL")
print("Jumlah hari :", len(historical))
print("Pesanan     :", historical["real_orders"].sum())
print("Periode     :",
      historical["date"].min().date(),
      "sampai",
      historical["date"].max().date())

print("\nSYNTHETIC")
print("Jumlah hari :", len(synthetic))
print("Pesanan     :", synthetic["synthetic_orders"].sum())
print("Periode     :",
      synthetic["date"].min().date(),
      "sampai",
      synthetic["date"].max().date())

print("\nWEB")
print("Jumlah hari :", len(web))
print("Pesanan     :", web["web_orders"].sum())

if len(web) > 0:
    print(
        "Periode     :",
        web["date"].min().date(),
        "sampai",
        web["date"].max().date()
    )


# =========================================================
# 10. VALIDASI KONSISTENSI PESANAN
# =========================================================

print("\n8. VALIDASI KONSISTENSI PESANAN")

source_orders = (
    df["real_orders"]
    + df["web_orders"]
    + df["synthetic_orders"]
)

assert (
    df["total_orders"] == source_orders
).all(), "Jumlah pesanan berdasarkan sumber tidak konsisten!"

assert (
    df["total_orders"].sum()
    == df["real_orders"].sum()
    + df["web_orders"].sum()
    + df["synthetic_orders"].sum()
), "Total pesanan keseluruhan tidak konsisten!"

print("Jumlah pesanan konsisten.")


# =========================================================
# 11. VALIDASI PENDAPATAN
# =========================================================

print("\n9. VALIDASI KONSISTENSI PENDAPATAN")

source_revenue = (
    df["real_revenue"]
    + df["web_revenue"]
    + df["synthetic_revenue"]
)

assert (
    (df["total_revenue"] - source_revenue).abs() < 0.01
).all(), "Pendapatan berdasarkan sumber tidak konsisten!"

print("Pendapatan konsisten.")


# =========================================================
# 12. VALIDASI BERAT CUCIAN
# =========================================================

print("\n10. VALIDASI KONSISTENSI BERAT")

source_kg = (
    df["real_kg"]
    + df["web_kg"]
    + df["synthetic_kg"]
)

assert (
    (df["total_kg"] - source_kg).abs() < 0.01
).all(), "Berat berdasarkan sumber tidak konsisten!"

print("Berat cucian konsisten.")


# =========================================================
# 13. PEMERIKSAAN NILAI NEGATIF
# =========================================================

print("\n11. CEK NILAI NEGATIF")

numeric_columns = df.select_dtypes(
    include="number"
).columns

negative_counts = (
    df[numeric_columns] < 0
).sum()

print(negative_counts[negative_counts > 0])

if (negative_counts > 0).any():
    raise ValueError("Terdapat nilai negatif pada dataset.")

print("Tidak terdapat nilai negatif.")


# =========================================================
# 14. VALIDASI TOTAL SUMBER DATA
# =========================================================

print("\n12. VALIDASI TOTAL SUMBER DATA")

assert df["real_orders"].sum() == 4602
assert df["web_orders"].sum() == 2
assert df["synthetic_orders"].sum() == 260

assert df["total_orders"].sum() == 4864

print("Historical : 4602")
print("Web        : 2")
print("Synthetic  : 260")
print("Total      : 4864")

print("Total sumber data sesuai hasil sinkronisasi Supabase.")


# =========================================================
# 15. KESIMPULAN AUDIT
# =========================================================

print("\n" + "=" * 60)
print("AUDIT DATASET SELESAI")
print("=" * 60)

print("Dataset berhasil melewati seluruh validasi.")
print("Jumlah observasi harian:", len(df))
print("Jumlah fitur:", len(df.columns))

print("\nCatatan:")
print("- Historical merupakan data historis.")
print("- Web merupakan pesanan dari aplikasi.")
print("- Synthetic merupakan data simulasi.")
print("- Data synthetic tidak boleh dianggap transaksi aktual.")
