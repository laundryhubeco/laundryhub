
from pathlib import Path
import pandas as pd


# =========================================================
# 1. KONFIGURASI
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"

INPUT_PATH = DATASET_DIR / "daily_orders_supabase_final.csv"
OUTPUT_PATH = DATASET_DIR / "daily_orders_real_supabase.csv"

START_DATE = "2025-12-01"
END_DATE = "2026-11-23"

EXPECTED_DAYS = 358
EXPECTED_ORDERS = 4602


# =========================================================
# 2. MEMBACA DATASET
# =========================================================

print("=" * 60)
print("MEMBANGUN DATASET HISTORIS UNTUK FORECASTING")
print("=" * 60)

df = pd.read_csv(
    INPUT_PATH,
    parse_dates=["date"]
)

print("Dataset sumber:", len(df), "baris")


# =========================================================
# 3. VALIDASI KOLOM
# =========================================================

required_columns = [
    "date",
    "real_orders",
    "web_orders",
    "synthetic_orders",
    "real_revenue",
    "real_kg",
    "active_customers",
    "day_of_week",
    "is_weekend",
    "is_month_start",
    "month",
    "is_holiday_closed",
    "is_pre_lebaran"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Kolom tidak ditemukan: {missing_columns}"
    )


# =========================================================
# 4. MEMISAHKAN DATA HISTORIS
# =========================================================

historical = df[
    (df["date"] >= START_DATE)
    & (df["date"] <= END_DATE)
    & (df["web_orders"] == 0)
    & (df["synthetic_orders"] == 0)
].copy()

historical = historical.sort_values("date").reset_index(drop=True)


# =========================================================
# 5. MENGGUNAKAN NILAI KHUSUS HISTORIS
# =========================================================

historical["total_orders"] = historical["real_orders"]
historical["total_revenue"] = historical["real_revenue"]
historical["total_kg"] = historical["real_kg"]


# =========================================================
# 6. MEMILIH FITUR MODELING
# =========================================================

columns = [
    "date",
    "total_orders",
    "total_revenue",
    "total_kg",
    "active_customers",
    "day_of_week",
    "is_weekend",
    "is_month_start",
    "month",
    "is_holiday_closed",
    "is_pre_lebaran"
]

historical = historical[columns].copy()


# =========================================================
# 7. VALIDASI DATASET HISTORIS
# =========================================================

print("\n" + "=" * 60)
print("VALIDASI DATASET HISTORIS")
print("=" * 60)

print("Jumlah baris:", len(historical))
print("Jumlah pesanan:", historical["total_orders"].sum())

print(
    "Periode:",
    historical["date"].min().date(),
    "sampai",
    historical["date"].max().date()
)

# Validasi jumlah hari
assert len(historical) == EXPECTED_DAYS, (
    f"Jumlah hari tidak sesuai: {len(historical)}"
)

# Validasi total pesanan
assert historical["total_orders"].sum() == EXPECTED_ORDERS, (
    "Total pesanan historis tidak sesuai."
)

# Validasi tanggal unik
assert historical["date"].is_unique, (
    "Terdapat tanggal duplikat."
)

# Validasi kelengkapan kalender
expected_dates = pd.date_range(
    start=START_DATE,
    end=END_DATE,
    freq="D"
)

assert historical["date"].tolist() == list(expected_dates), (
    "Rentang tanggal historis tidak lengkap."
)

# Validasi missing value
assert historical.isnull().sum().sum() == 0, (
    "Terdapat missing value."
)

# Validasi tidak ada nilai negatif
numeric_columns = historical.select_dtypes(
    include="number"
).columns

assert not (historical[numeric_columns] < 0).any().any(), (
    "Terdapat nilai negatif."
)

print("\nSemua validasi historis berhasil.")


# =========================================================
# 8. RINGKASAN DATASET
# =========================================================

print("\nRingkasan variabel:")
print(
    historical[
        [
            "total_orders",
            "total_revenue",
            "total_kg",
            "active_customers"
        ]
    ].describe().round(2)
)

print("\nJumlah hari tanpa pesanan:")
print((historical["total_orders"] == 0).sum())


# =========================================================
# 9. MENYIMPAN DATASET
# =========================================================

historical.to_csv(
    OUTPUT_PATH,
    index=False,
    date_format="%Y-%m-%d"
)

print("\n" + "=" * 60)
print("DATASET HISTORIS BERHASIL DIBUAT")
print("=" * 60)

print("Lokasi:", OUTPUT_PATH)
print("Ukuran:", historical.shape)

print("\nKolom:")
print(historical.columns.tolist())

print("\n5 baris terakhir:")
print(historical.tail().to_string(index=False))
