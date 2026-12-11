
from pathlib import Path
from datetime import date, timedelta

import pandas as pd


# =========================================================
# 1. KONFIGURASI
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset"

ORDERS_FILE = DATA_DIR / "orders_supabase.csv"
ITEMS_FILE = DATA_DIR / "order_items_supabase.csv"
OLD_DAILY_FILE = DATA_DIR / "daily_orders.csv"

OUTPUT_FILE = DATA_DIR / "daily_orders_supabase_final.csv"

TIMEZONE = "Asia/Jakarta"

IDUL_FITRI = [date(2026, 3, 20)]
LIBUR_HARI = 2

VALID_SOURCES = {"historical", "web", "synthetic"}


# =========================================================
# 2. MEMBACA DATA
# =========================================================

print("=" * 60)
print("MEMBANGUN DATASET FORECASTING LAUNDRYHUB")
print("=" * 60)

orders = pd.read_csv(ORDERS_FILE)
items = pd.read_csv(ITEMS_FILE)
old_daily = pd.read_csv(OLD_DAILY_FILE)

print(f"Orders       : {len(orders)}")
print(f"Order items  : {len(items)}")
print(f"Dataset lama : {len(old_daily)}")


# =========================================================
# 3. VALIDASI DATA
# =========================================================

required_orders = [
    "id",
    "customer_id",
    "date",
    "total_amount",
    "data_source"
]

required_items = [
    "order_id",
    "quantity",
    "unit_snapshot"
]

for col in required_orders:
    if col not in orders.columns:
        raise ValueError(f"Kolom orders tidak ditemukan: {col}")

for col in required_items:
    if col not in items.columns:
        raise ValueError(f"Kolom order_items tidak ditemukan: {col}")

if orders["id"].duplicated().any():
    raise ValueError("Terdapat ID pesanan duplikat.")

if orders["id"].isna().any():
    raise ValueError("Terdapat ID pesanan kosong.")

if items["order_id"].isna().any():
    raise ValueError("Terdapat detail pesanan tanpa order_id.")

if items["order_id"].isin(orders["id"]).all() is False:
    raise ValueError("Terdapat order_items yang tidak memiliki pasangan di orders.")

orders["data_source"] = (
    orders["data_source"]
    .astype(str)
    .str.strip()
    .str.lower()
)

unknown_sources = set(orders["data_source"].unique()) - VALID_SOURCES

if unknown_sources:
    raise ValueError(
        f"Terdapat sumber data yang tidak dikenal: {unknown_sources}"
    )

print("\nDistribusi sumber data:")
print(orders["data_source"].value_counts())


# =========================================================
# 4. NORMALISASI TIPE DATA
# =========================================================

orders["date"] = pd.to_datetime(
    orders["date"],
    errors="coerce"
).dt.normalize()

orders["total_amount"] = pd.to_numeric(
    orders["total_amount"],
    errors="coerce"
)

items["quantity"] = pd.to_numeric(
    items["quantity"],
    errors="coerce"
)

if orders["date"].isna().any():
    raise ValueError("Ada tanggal pesanan yang tidak valid.")

if orders["total_amount"].isna().any():
    raise ValueError("Ada total_amount yang tidak valid.")

if items["quantity"].isna().any():
    raise ValueError("Ada quantity yang tidak valid.")

if (orders["total_amount"] < 0).any():
    raise ValueError("Terdapat total_amount negatif.")

if (items["quantity"] < 0).any():
    raise ValueError("Terdapat quantity negatif.")


# =========================================================
# 5. MENGHITUNG BERAT CUCIAN DALAM KG
# =========================================================

items["unit_normalized"] = (
    items["unit_snapshot"]
    .astype(str)
    .str.strip()
    .str.lower()
)

items["quantity_kg"] = items["quantity"].where(
    items["unit_normalized"] == "kg",
    0
)

item_summary = (
    items.groupby("order_id")
    .agg(
        total_kg=("quantity_kg", "sum"),
        total_item_lines=("order_id", "size")
    )
    .reset_index()
)

order_detail = orders.merge(
    item_summary,
    left_on="id",
    right_on="order_id",
    how="left",
    validate="one_to_one"
)

order_detail["total_kg"] = (
    order_detail["total_kg"].fillna(0)
)


# =========================================================
# 6. MEMISAHKAN SUMBER DATA
# =========================================================

order_detail["is_historical"] = (
    order_detail["data_source"] == "historical"
)

order_detail["is_web"] = (
    order_detail["data_source"] == "web"
)

order_detail["is_synthetic"] = (
    order_detail["data_source"] == "synthetic"
)

# Jumlah pesanan
order_detail["real_count"] = (
    order_detail["is_historical"].astype(int)
)

order_detail["web_count"] = (
    order_detail["is_web"].astype(int)
)

order_detail["synthetic_count"] = (
    order_detail["is_synthetic"].astype(int)
)

# Pendapatan
order_detail["real_revenue"] = order_detail["total_amount"].where(
    order_detail["is_historical"], 0
)

order_detail["web_revenue"] = order_detail["total_amount"].where(
    order_detail["is_web"], 0
)

order_detail["synthetic_revenue"] = order_detail["total_amount"].where(
    order_detail["is_synthetic"], 0
)

# Berat cucian
order_detail["real_kg"] = order_detail["total_kg"].where(
    order_detail["is_historical"], 0
)

order_detail["web_kg"] = order_detail["total_kg"].where(
    order_detail["is_web"], 0
)

order_detail["synthetic_kg"] = order_detail["total_kg"].where(
    order_detail["is_synthetic"], 0
)


# =========================================================
# 7. AGREGASI HARIAN
# =========================================================

daily = (
    order_detail.groupby("date")
    .agg(
        total_orders=("id", "nunique"),
        total_revenue=("total_amount", "sum"),
        total_kg=("total_kg", "sum"),
        active_customers=("customer_id", "nunique"),

        real_orders=("real_count", "sum"),
        web_orders=("web_count", "sum"),
        synthetic_orders=("synthetic_count", "sum"),

        real_revenue=("real_revenue", "sum"),
        web_revenue=("web_revenue", "sum"),
        synthetic_revenue=("synthetic_revenue", "sum"),

        real_kg=("real_kg", "sum"),
        web_kg=("web_kg", "sum"),
        synthetic_kg=("synthetic_kg", "sum")
    )
    .reset_index()
)

# Melengkapi tanggal tanpa pesanan
date_range = pd.date_range(
    daily["date"].min(),
    daily["date"].max(),
    freq="D"
)

daily = (
    daily.set_index("date")
    .reindex(date_range, fill_value=0)
    .rename_axis("date")
    .reset_index()
)


# =========================================================
# 8. FEATURE ENGINEERING KALENDER
# =========================================================

daily["day_of_week"] = daily["date"].dt.day_of_week

daily["is_weekend"] = (
    daily["day_of_week"] >= 5
).astype(int)

daily["is_month_start"] = (
    daily["date"].dt.day <= 5
).astype(int)

daily["month"] = daily["date"].dt.month

libur = set()
pra_lebaran = set()

for tanggal in IDUL_FITRI:
    libur |= {
        tanggal + timedelta(days=i)
        for i in range(LIBUR_HARI)
    }

    pra_lebaran |= {
        tanggal - timedelta(days=i)
        for i in range(1, 15)
    }

daily["is_holiday_closed"] = (
    daily["date"].dt.date.isin(libur)
).astype(int)

daily["is_pre_lebaran"] = (
    daily["date"].dt.date.isin(pra_lebaran)
).astype(int)


# =========================================================
# 9. MENGATUR TIPE DATA DAN PEMBULATAN
# =========================================================

integer_columns = [
    "total_orders",
    "active_customers",
    "real_orders",
    "web_orders",
    "synthetic_orders",
    "day_of_week",
    "is_weekend",
    "is_month_start",
    "month",
    "is_holiday_closed",
    "is_pre_lebaran"
]

for col in integer_columns:
    daily[col] = daily[col].astype(int)

numeric_columns = [
    "total_revenue",
    "total_kg",
    "real_revenue",
    "web_revenue",
    "synthetic_revenue",
    "real_kg",
    "web_kg",
    "synthetic_kg"
]

for col in numeric_columns:
    daily[col] = daily[col].round(2)


# =========================================================
# 10. VALIDASI HASIL
# =========================================================

print("\n" + "=" * 60)
print("VALIDASI DATASET")
print("=" * 60)

print("Total pesanan historis :", daily["real_orders"].sum())
print("Total pesanan web      :", daily["web_orders"].sum())
print("Total pesanan sintetis :", daily["synthetic_orders"].sum())
print("Total seluruh pesanan  :", daily["total_orders"].sum())

print("Jumlah tanggal         :", len(daily))
print("Total berat kg         :", daily["total_kg"].sum())
print("Total pendapatan       :", daily["total_revenue"].sum())

# Validasi total pesanan
assert daily["total_orders"].sum() == len(orders), (
    "Jumlah pesanan harian tidak sama dengan jumlah data orders."
)

# Validasi pembagian sumber data
assert (
    daily["real_orders"].sum()
    + daily["web_orders"].sum()
    + daily["synthetic_orders"].sum()
    == daily["total_orders"].sum()
), "Jumlah pesanan berdasarkan sumber data tidak cocok!"

# Validasi jumlah pesanan setiap tanggal
assert (
    daily["total_orders"]
    == (
        daily["real_orders"]
        + daily["web_orders"]
        + daily["synthetic_orders"]
    )
).all(), "Pembagian sumber data pada beberapa tanggal tidak cocok!"

# Validasi pendapatan
assert abs(
    daily["total_revenue"].sum()
    - (
        daily["real_revenue"].sum()
        + daily["web_revenue"].sum()
        + daily["synthetic_revenue"].sum()
    )
) < 0.01, "Total pendapatan berdasarkan sumber data tidak cocok!"

# Validasi berat
assert abs(
    daily["total_kg"].sum()
    - (
        daily["real_kg"].sum()
        + daily["web_kg"].sum()
        + daily["synthetic_kg"].sum()
    )
) < 0.01, "Total berat berdasarkan sumber data tidak cocok!"

print("\nSemua validasi sumber data berhasil.")


# =========================================================
# 11. MEMBANDINGKAN DENGAN DATASET LAMA
# =========================================================

print("\nPemeriksaan dataset lama pada periode yang sama:")

old_daily["date"] = pd.to_datetime(
    old_daily["date"],
    errors="coerce"
).dt.normalize()

comparison = daily.merge(
    old_daily,
    on="date",
    how="inner",
    suffixes=("_baru", "_lama")
)

for col in [
    "total_orders",
    "total_revenue",
    "total_kg",
    "active_customers"
]:
    col_baru = col + "_baru"
    col_lama = col + "_lama"

    if col_baru in comparison.columns and col_lama in comparison.columns:
        diff = (
            comparison[col_baru] - comparison[col_lama]
        ).abs()

        print(
            f"{col}:",
            "SAMA" if (diff < 0.01).all() else "ADA PERBEDAAN"
        )


# =========================================================
# 12. SIMPAN DATASET BARU
# =========================================================

daily.to_csv(
    OUTPUT_FILE,
    index=False,
    date_format="%Y-%m-%d"
)

print("\n" + "=" * 60)
print("DATASET BERHASIL DIBUAT")
print("=" * 60)

print("Lokasi:", OUTPUT_FILE)
print("Ukuran:", daily.shape)

print("\nKolom dataset:")
print(daily.columns.tolist())

print("\nContoh 5 baris terakhir:")
print(daily.tail(5).to_string(index=False))
