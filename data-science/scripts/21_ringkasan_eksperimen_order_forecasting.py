
import pandas as pd
from pathlib import Path

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = BASE_DIR / "results"
OUTPUT_FILE = RESULT_DIR / "ringkasan_eksperimen_order_forecasting.csv"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. HASIL EKSPERIMEN MODEL
# ==========================================

hasil = [
    {
        "Eksperimen": "Baseline Random Forest",
        "Model": "Random Forest",
        "MAE": 4.87,
        "RMSE": 6.18,
        "Keterangan": "Model awal"
    },
    {
        "Eksperimen": "Tuning Random Forest",
        "Model": "Random Forest Tuning",
        "MAE": 4.83,
        "RMSE": 6.05,
        "Keterangan": "Hyperparameter tuning"
    },
    {
        "Eksperimen": "Model Alternatif",
        "Model": "Gradient Boosting",
        "MAE": 5.704,
        "RMSE": 6.921,
        "Keterangan": "Perbandingan model alternatif"
    },
    {
        "Eksperimen": "Feature Engineering",
        "Model": "Random Forest",
        "MAE": 4.812,
        "RMSE": 6.067,
        "Keterangan": "Penambahan lag dan rolling features"
    },
    {
        "Eksperimen": "Bias Correction",
        "Model": "Ridge Regression",
        "MAE": 3.810,
        "RMSE": 4.947,
        "Keterangan": "Evaluasi dengan OOF bias correction; angka ini adalah model tanpa koreksi"
    },
    {
        "Eksperimen": "Walk Forward Backtesting",
        "Model": "Ridge Regression",
        "MAE": 3.739,
        "RMSE": 4.955,
        "Keterangan": "Prediksi satu hari ke depan secara berurutan"
    },
    {
        "Eksperimen": "Weighted Ridge",
        "Model": "Weighted Ridge",
        "MAE": 3.742,
        "RMSE": 4.845,
        "Keterangan": "Validasi multi-fold, 120 prediksi"
    }
]

df_hasil = pd.DataFrame(hasil)

# ==========================================
# 3. HASIL VALIDASI MULTI-FOLD
# ==========================================

validasi_fold = [
    ["Fold 1", "Ridge Biasa", 3.967, 5.122],
    ["Fold 1", "Weighted Ridge", 3.767, 4.868],
    ["Fold 2", "Ridge Biasa", 3.933, 4.892],
    ["Fold 2", "Weighted Ridge", 3.967, 5.063],
    ["Fold 3", "Ridge Biasa", 3.733, 4.817],
    ["Fold 3", "Weighted Ridge", 3.533, 4.524],
    ["Fold 4", "Ridge Biasa", 3.567, 4.963],
    ["Fold 4", "Weighted Ridge", 3.700, 4.909],
]

df_fold = pd.DataFrame(
    validasi_fold,
    columns=["Fold", "Model", "MAE", "RMSE"]
)

# ==========================================
# 4. HASIL BERDASARKAN KATEGORI
# ==========================================

kategori = [
    ["Pesanan Normal", "Ridge Biasa", 2.922, 3.731],
    ["Pesanan Normal", "Weighted Ridge", 3.267, 4.216],
    ["Pesanan Tinggi", "Ridge Biasa", 6.433, 7.499],
    ["Pesanan Tinggi", "Weighted Ridge", 5.167, 6.369],
]

df_kategori = pd.DataFrame(
    kategori,
    columns=["Kategori", "Model", "MAE", "RMSE"]
)

# ==========================================
# 5. SIMPAN HASIL
# ==========================================

with pd.ExcelWriter(
    RESULT_DIR / "ringkasan_eksperimen_order_forecasting.xlsx"
) as writer:
    df_hasil.to_excel(
        writer, sheet_name="Perbandingan Model", index=False
    )
    df_fold.to_excel(
        writer, sheet_name="Validasi Multi Fold", index=False
    )
    df_kategori.to_excel(
        writer, sheet_name="Kategori Pesanan", index=False
    )

df_hasil.to_csv(OUTPUT_FILE, index=False)

# ==========================================
# 6. TAMPILKAN RINGKASAN
# ==========================================

print("=" * 55)
print("RINGKASAN EKSPERIMEN ORDER FORECASTING")
print("=" * 55)

print("\nPERBANDINGAN MODEL")
print(df_hasil.to_string(index=False))

print("\nVALIDASI MULTI-FOLD")
print(df_fold.to_string(index=False))

print("\nHASIL BERDASARKAN KATEGORI")
print(df_kategori.to_string(index=False))

print("\nKESIMPULAN")
print("- Weighted Ridge memiliki MAE dan RMSE keseluruhan sedikit lebih rendah.")
print("- Ridge Biasa lebih baik untuk kategori pesanan normal.")
print("- Weighted Ridge lebih baik untuk kategori pesanan tinggi.")
print("- Weighted Ridge belum unggul secara konsisten pada seluruh fold.")
print("- Keduanya masih perlu diuji menggunakan data transaksi laundry aktual.")

print("\nFile berhasil disimpan:")
print(RESULT_DIR / "ringkasan_eksperimen_order_forecasting.xlsx")
print(OUTPUT_FILE)
