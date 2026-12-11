
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from supabase import create_client


# =========================================================
# 1. KONFIGURASI
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_DIR / "data-science" / "dataset"

DATASET_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(PROJECT_DIR / ".env")

SUPABASE_URL = os.getenv("VITE_SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SECRET_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    sys.exit(
        "ERROR: VITE_SUPABASE_URL atau "
        "SUPABASE_SECRET_KEY belum tersedia di .env"
    )

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

TIMEZONE = "Asia/Jakarta"
PAGE_SIZE = 1000


# =========================================================
# 2. FUNGSI MENGAMBIL SELURUH DATA DENGAN PAGINATION
# =========================================================

def fetch_all(table_name):
    print(f"\nMengambil data tabel {table_name}...")

    all_rows = []
    start = 0

    while True:
        response = (
            supabase.table(table_name)
            .select("*")
            .range(start, start + PAGE_SIZE - 1)
            .execute()
        )

        rows = response.data or []
        all_rows.extend(rows)

        print(f"  Berhasil mengambil: {len(all_rows)} baris")

        if len(rows) < PAGE_SIZE:
            break

        start += PAGE_SIZE

    print(f"Total {table_name}: {len(all_rows)}")
    return pd.DataFrame(all_rows)


# =========================================================
# 3. AMBIL ORDERS DAN ORDER_ITEMS
# =========================================================

orders = fetch_all("orders")
items = fetch_all("order_items")

if orders.empty:
    sys.exit("ERROR: Tabel orders kosong.")

if items.empty:
    sys.exit("ERROR: Tabel order_items kosong.")

# Validasi ID pesanan
if orders["id"].duplicated().any():
    sys.exit("ERROR: Ditemukan ID pesanan duplikat.")

# Validasi detail pesanan
if items["order_id"].isna().any():
    sys.exit("ERROR: Ada order_items tanpa order_id.")

# Pastikan semua detail memiliki pesanan induk
order_ids = set(orders["id"])
item_order_ids = set(items["order_id"])

orphan_items = item_order_ids - order_ids

if orphan_items:
    sys.exit(
        f"ERROR: Ada {len(orphan_items)} order_id "
        "yang tidak ditemukan di tabel orders."
    )


# =========================================================
# 4. NORMALISASI DATA PESANAN
# =========================================================

orders["received_at"] = pd.to_datetime(
    orders["received_at"],
    format="mixed",
    utc=True
)

orders["date"] = (
    orders["received_at"]
    .dt.tz_convert(TIMEZONE)
    .dt.date
)

orders["total_amount"] = pd.to_numeric(
    orders["total_amount"], errors="coerce"
)

# =========================================================
# PENANDA SUMBER DATA
# =========================================================

order_code = orders["order_code"].fillna("").astype(str)

orders["data_source"] = "historical"

# Data sintetis
orders.loc[
    order_code.str.startswith("SYN-LH-"),
    "data_source"
] = "synthetic"

# Pesanan dari aplikasi LaundryHub
orders.loc[
    order_code.str.startswith("LH-"),
    "data_source"
] = "web"

print("\nDistribusi sumber data:")
print(orders["data_source"].value_counts())


# =========================================================
# 5. SIMPAN DATA DETAIL PESANAN
# =========================================================

items["quantity"] = pd.to_numeric(
    items["quantity"], errors="coerce"
)

items["unit_price"] = pd.to_numeric(
    items["unit_price"], errors="coerce"
)

items["line_total"] = pd.to_numeric(
    items["line_total"], errors="coerce"
)

# Simpan data pesanan dengan seluruh kolom aslinya
orders.to_csv(
    DATASET_DIR / "orders_supabase.csv",
    index=False
)

items.to_csv(
    DATASET_DIR / "order_items_supabase.csv",
    index=False
)


# =========================================================
# 6. AGREGASI DETAIL BERDASARKAN PESANAN
# =========================================================

item_summary = (
    items.groupby("order_id")
    .agg(
        total_quantity=("quantity", "sum"),
        total_item_lines=("id", "count"),
        total_item_amount=("line_total", "sum")
    )
    .reset_index()
)

# Satu baris per pesanan
orders_detail = orders.merge(
    item_summary,
    left_on="id",
    right_on="order_id",
    how="left",
    validate="one_to_one"
)

if len(orders_detail) != len(orders):
    sys.exit("ERROR: Jumlah pesanan berubah setelah penggabungan.")


# =========================================================
# 7. AGREGASI HARIAN
# =========================================================

daily = (
    orders.groupby("date")
    .agg(
        total_orders=("id", "nunique"),
        total_revenue=("total_amount", "sum"),
        active_customers=("customer_id", "nunique")
    )
    .reset_index()
)

# Isi tanggal yang tidak memiliki pesanan dengan nol
daily["date"] = pd.to_datetime(daily["date"])

daily = (
    daily.set_index("date")
    .asfreq("D", fill_value=0)
    .rename_axis("date")
    .reset_index()
)

daily["day_of_week"] = daily["date"].dt.day_of_week
daily["is_weekend"] = (
    daily["day_of_week"] >= 5
).astype(int)

daily["is_month_start"] = (
    daily["date"].dt.day <= 5
).astype(int)

daily["month"] = daily["date"].dt.month

daily["total_orders"] = daily["total_orders"].astype(int)
daily["active_customers"] = daily["active_customers"].astype(int)

# Simpan hasil agregasi
daily.to_csv(
    DATASET_DIR / "daily_orders_supabase.csv",
    index=False
)


# =========================================================
# 8. VALIDASI HASIL
# =========================================================

print("\n" + "=" * 55)
print("VALIDASI SINKRONISASI SUPABASE")
print("=" * 55)

print(f"Total pesanan Supabase : {len(orders)}")
print(f"Total detail pesanan   : {len(items)}")
print(f"Total hasil gabungan   : {len(orders_detail)}")
print(f"Total tanggal harian   : {len(daily)}")

print("\nDistribusi sumber data:")
print(orders["data_source"].value_counts())

print("\nPeriode data:")
print(f"Awal : {daily['date'].min().date()}")
print(f"Akhir: {daily['date'].max().date()}")

print("\nTotal pesanan harian:")
print(daily["total_orders"].sum())

print("\nPemeriksaan:")
print(
    "Jumlah pesanan cocok:",
    len(orders) == len(orders_detail)
)

print(
    "Jumlah pesanan harian cocok:",
    daily["total_orders"].sum() == len(orders)
)

print("\nFile berhasil disimpan:")
print(DATASET_DIR / "orders_supabase.csv")
print(DATASET_DIR / "order_items_supabase.csv")
print(DATASET_DIR / "daily_orders_supabase.csv")
