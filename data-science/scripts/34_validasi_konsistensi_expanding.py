
import pandas as pd
import numpy as np
from pathlib import Path

# =====================================================
# 1. PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = BASE_DIR / "results"

PATH_EXPANDING = RESULT_DIR / "hasil_tuning_bobot_expanding.csv"
PATH_BASELINE = RESULT_DIR / "hasil_validasi_model_supabase.csv"

OUTPUT_PATH = RESULT_DIR / "pemeriksaan_konsistensi_expanding.csv"

# =====================================================
# 2. MEMBACA HASIL
# =====================================================

expanding = pd.read_csv(PATH_EXPANDING, parse_dates=["date"])
baseline = pd.read_csv(PATH_BASELINE, parse_dates=["date"])

# Bobot 1.0 dibandingkan dengan Ridge biasa
expanding_1 = expanding[
    expanding["weight_high"] == 1.0
].copy()

ridge = baseline[
    baseline["model"] == "Ridge"
].copy()

# Bobot 2.0 dibandingkan dengan Weighted Ridge
expanding_2 = expanding[
    expanding["weight_high"] == 2.0
].copy()

weighted = baseline[
    baseline["model"] == "Weighted_Ridge"
].copy()


# =====================================================
# 3. FUNGSI PEMBANDING
# =====================================================

def bandingkan(data_a, data_b, nama):

    kolom = [
        "fold",
        "date",
        "actual_orders",
        "prediction_raw",
        "predicted_orders",
        "training_rows"
    ]

    a = data_a[kolom].copy()
    b = data_b[kolom].copy()

    hasil = a.merge(
        b,
        on=["fold", "date"],
        how="outer",
        suffixes=("_expanding", "_baseline"),
        indicator=True
    )

    lengkap = (hasil["_merge"] == "both").all()

    if lengkap:
        hasil["actual_sama"] = (
            hasil["actual_orders_expanding"]
            == hasil["actual_orders_baseline"]
        )

        hasil["prediksi_mentah_sama"] = np.isclose(
            hasil["prediction_raw_expanding"],
            hasil["prediction_raw_baseline"],
            rtol=1e-10,
            atol=1e-10
        )

        hasil["prediksi_akhir_sama"] = (
            hasil["predicted_orders_expanding"]
            == hasil["predicted_orders_baseline"]
        )

        hasil["training_sama"] = (
            hasil["training_rows_expanding"]
            == hasil["training_rows_baseline"]
        )

        kolom_cek = [
            "actual_sama",
            "prediksi_mentah_sama",
            "prediksi_akhir_sama",
            "training_sama"
        ]

        hasil["semua_sama"] = hasil[kolom_cek].all(axis=1)

    else:
        hasil["semua_sama"] = False

    jumlah_sama = hasil["semua_sama"].sum()

    print("\n==========", nama, "==========")
    print("Jumlah tanggal:", len(hasil))
    print("Prediksi konsisten:", jumlah_sama)
    print("Prediksi berbeda:", len(hasil) - jumlah_sama)

    if jumlah_sama == len(hasil) and lengkap:
        print("HASIL: SELURUH PREDIKSI IDENTIK.")
    else:
        print("HASIL: DITEMUKAN PERBEDAAN.")

        print(
            hasil.loc[
                ~hasil["semua_sama"],
                ["fold", "date", "_merge"]
            ].head(15).to_string(index=False)
        )

    hasil["perbandingan"] = nama

    return hasil


# =====================================================
# 4. MEMBANDINGKAN KEDUA MODEL
# =====================================================

hasil_1 = bandingkan(
    expanding_1,
    ridge,
    "Bobot 1.0 vs Ridge"
)

hasil_2 = bandingkan(
    expanding_2,
    weighted,
    "Bobot 2.0 vs Weighted Ridge"
)

# =====================================================
# 5. MENYIMPAN HASIL
# =====================================================

hasil_akhir = pd.concat(
    [hasil_1, hasil_2],
    ignore_index=True
)

hasil_akhir.to_csv(OUTPUT_PATH, index=False)

print("\n========== PEMERIKSAAN SELESAI ==========")
print("File hasil:", OUTPUT_PATH)
