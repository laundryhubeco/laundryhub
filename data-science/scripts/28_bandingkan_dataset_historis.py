
from pathlib import Path

import pandas as pd
import numpy as np


# =========================================================
# 1. KONFIGURASI
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"

OLD_PATH = DATASET_DIR / "daily_orders.csv"
NEW_PATH = DATASET_DIR / "daily_orders_real_supabase.csv"

COLUMNS_TO_COMPARE = [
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

TOLERANCE = 0.01


# =========================================================
# 2. MEMBACA DATASET
# =========================================================

print("=" * 60)
print("VALIDASI KESETARAAN DATASET HISTORIS")
print("=" * 60)

old = pd.read_csv(
    OLD_PATH,
    parse_dates=["date"]
)

new = pd.read_csv(
    NEW_PATH,
    parse_dates=["date"]
)

print("\nINFORMASI DATASET")
print("Dataset lama :", len(old), "baris")
print("Dataset baru :", len(new), "baris")


# =========================================================
# 3. VALIDASI STRUKTUR KOLOM
# =========================================================

required_columns = ["date"] + COLUMNS_TO_COMPARE

for name, df in [("lama", old), ("baru", new)]:
    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom dataset {name} tidak ditemukan: {missing_columns}"
        )

    if df["date"].isna().any():
        raise ValueError(
            f"Terdapat tanggal tidak valid pada dataset {name}."
        )

    if df["date"].duplicated().any():
        raise ValueError(
            f"Terdapat tanggal duplikat pada dataset {name}."
        )

    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)


# =========================================================
# 4. INFORMASI RENTANG TANGGAL
# =========================================================

print("\nRENTANG TANGGAL")

print(
    "Dataset lama:",
    old["date"].min().date(),
    "sampai",
    old["date"].max().date()
)

print(
    "Dataset baru:",
    new["date"].min().date(),
    "sampai",
    new["date"].max().date()
)


# =========================================================
# 5. MEMERIKSA KESESUAIAN TANGGAL
# =========================================================

print("\nPEMERIKSAAN TANGGAL")

old_dates = set(old["date"])
new_dates = set(new["date"])

missing_in_new = sorted(old_dates - new_dates)
additional_in_new = sorted(new_dates - old_dates)

print("Tanggal lama yang tidak ada di dataset baru:",
      len(missing_in_new))

print("Tanggal tambahan di dataset baru:",
      len(additional_in_new))

if missing_in_new:
    print("Contoh tanggal yang hilang:", missing_in_new[:5])

if additional_in_new:
    print("Contoh tanggal tambahan:", additional_in_new[:5])

same_dates = old_dates == new_dates

print(
    "Kesesuaian tanggal:",
    "SAMA" if same_dates else "BERBEDA"
)


# =========================================================
# 6. MEMBANDINGKAN DATASET
# =========================================================

print("\n" + "=" * 60)
print("HASIL PERBANDINGAN SETIAP KOLOM")
print("=" * 60)

comparison = old.merge(
    new,
    on="date",
    how="inner",
    suffixes=("_lama", "_baru"),
    validate="one_to_one"
)

all_values_same = True

for col in COLUMNS_TO_COMPARE:

    old_values = pd.to_numeric(
        comparison[f"{col}_lama"],
        errors="coerce"
    )

    new_values = pd.to_numeric(
        comparison[f"{col}_baru"],
        errors="coerce"
    )

    # Periksa missing value
    missing_same = (
        old_values.isna() == new_values.isna()
    ).all()

    # Bandingkan nilai numerik
    values_same = np.isclose(
        old_values.fillna(0).to_numpy(dtype=float),
        new_values.fillna(0).to_numpy(dtype=float),
        rtol=0,
        atol=TOLERANCE
    ).all()

    same = missing_same and values_same

    if same:
        print(f"{col}: SAMA")
    else:
        print(f"{col}: BERBEDA")
        all_values_same = False

        differences = (
            old_values - new_values
        ).abs()

        print(
            "  Jumlah perbedaan:",
            int(
                (
                    differences.fillna(0) > TOLERANCE
                ).sum()
            )
        )

        if differences.notna().any():
            print(
                "  Selisih terbesar:",
                round(differences.max(), 4)
            )


# =========================================================
# 7. KESIMPULAN
# =========================================================

print("\n" + "=" * 60)
print("KESIMPULAN VALIDASI")
print("=" * 60)

print("Jumlah baris sama:", len(old) == len(new))
print("Tanggal sama     :", same_dates)
print("Nilai kolom sama :", all_values_same)

all_same = (
    len(old) == len(new)
    and same_dates
    and all_values_same
)

if all_same:
    print("\nSELURUH DATASET IDENTIK.")
    print(
        "Dataset historis baru konsisten dengan "
        "dataset yang digunakan sebelumnya."
    )
else:
    print("\nMASIH ADA PERBEDAAN DATASET.")
    print(
        "Periksa informasi tanggal dan kolom "
        "yang ditampilkan di atas."
    )

print("\n" + "=" * 60)
print("PROSES PERBANDINGAN SELESAI")
print("=" * 60)
