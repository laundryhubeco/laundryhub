
from pathlib import Path
from datetime import date, timedelta
import os

import joblib
import numpy as np
import pandas as pd

from dotenv import load_dotenv
from supabase import create_client


# =========================================================
# 1. KONFIGURASI
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_DIR / "data-science" / "models"

MODEL_PATH = MODEL_DIR / "order_forecasting_ridge_final.joblib"

TIMEZONE = "Asia/Jakarta"
PAGE_SIZE = 1000

# Tanggal awal dataset training
BASE_DATE = pd.Timestamp("2025-12-01")

# Kalender sama dengan script 25
IDUL_FITRI = [date(2026, 3, 20)]
LIBUR_HARI = 2

FEATURES = [
    "day_of_week",
    "is_weekend",
    "is_month_start",
    "month",
    "is_holiday_closed",
    "is_pre_lebaran",
    "trend",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "lag_14",
    "rolling_mean_14",
    "rolling_std_7",
    "rolling_max_7"
]


# =========================================================
# 2. KONEKSI SUPABASE
# =========================================================

load_dotenv(PROJECT_DIR / ".env")

SUPABASE_URL = os.getenv("VITE_SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SECRET_KEY")


def get_supabase_client():

    if not SUPABASE_URL or not SUPABASE_KEY:
        raise ValueError(
            "Konfigurasi Supabase belum tersedia di .env"
        )

    return create_client(
        SUPABASE_URL,
        SUPABASE_KEY
    )


# =========================================================
# 3. MENGAMBIL SELURUH DATA PESANAN
# =========================================================

def fetch_all_orders():

    supabase = get_supabase_client()

    all_rows = []
    start = 0

    while True:

        response = (
            supabase.table("orders")
            .select(
                "id,order_code,customer_id,received_at"
            )
            .range(
                start,
                start + PAGE_SIZE - 1
            )
            .execute()
        )

        rows = response.data or []

        all_rows.extend(rows)

        if len(rows) < PAGE_SIZE:
            break

        start += PAGE_SIZE

    if not all_rows:
        raise ValueError(
            "Tidak ada data pesanan di Supabase."
        )

    orders = pd.DataFrame(all_rows)

    if orders["id"].duplicated().any():
        raise ValueError(
            "Terdapat ID pesanan duplikat."
        )

    if orders["received_at"].isna().any():
        raise ValueError(
            "Terdapat pesanan tanpa received_at."
        )

    return orders


# =========================================================
# 4. KLASIFIKASI SUMBER DATA
# =========================================================

def classify_sources(orders):

    order_code = (
        orders["order_code"]
        .fillna("")
        .astype(str)
    )

    orders["data_source"] = "historical_dummy"

    orders.loc[
        order_code.str.startswith("SYN-LH-"),
        "data_source"
    ] = "synthetic"

    orders.loc[
        order_code.str.startswith("LH-"),
        "data_source"
    ] = "web"

    return orders


# =========================================================
# 5. AGREGASI PESANAN HARIAN
# =========================================================

def build_daily_data(orders):

    orders = orders.copy()

    orders["received_at"] = pd.to_datetime(
        orders["received_at"],
        utc=True,
        errors="coerce"
    )

    if orders["received_at"].isna().any():
        raise ValueError(
            "Ada received_at yang tidak valid."
        )

    # Konversi UTC ke waktu Jakarta
    orders["date"] = (
        orders["received_at"]
        .dt.tz_convert(TIMEZONE)
        .dt.date
    )

    orders = classify_sources(orders)

    # Hitung jumlah pesanan seluruh sumber
    daily = (
        orders.groupby("date")
        .agg(
            total_orders=("id", "nunique")
        )
        .reset_index()
    )

    daily["date"] = pd.to_datetime(
        daily["date"]
    )

    if (daily["date"] < BASE_DATE).any():
        raise ValueError(
            "Ada tanggal pesanan sebelum tanggal awal dataset."
        )

    # Lengkapi kalender harian
    date_range = pd.date_range(
        start=BASE_DATE,
        end=daily["date"].max(),
        freq="D"
    )

    daily = (
        daily.set_index("date")
        .reindex(date_range, fill_value=0)
        .rename_axis("date")
        .reset_index()
    )

    daily["total_orders"] = (
        daily["total_orders"].astype(int)
    )

    return daily, orders


# =========================================================
# 6. MEMBENTUK FITUR HARI KALENDER
# =========================================================

def get_calendar_features(target_date):

    day_of_week = target_date.dayofweek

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

    return {
        "day_of_week": day_of_week,

        "is_weekend": int(
            day_of_week >= 5
        ),

        "is_month_start": int(
            target_date.day <= 5
        ),

        "month": target_date.month,

        "is_holiday_closed": int(
            target_date.date() in libur
        ),

        "is_pre_lebaran": int(
            target_date.date() in pra_lebaran
        )
    }


# =========================================================
# 7. MEMBENTUK 14 FITUR MODEL
# =========================================================

def build_prediction_features(daily):

    if len(daily) < 14:
        raise ValueError(
            "Riwayat minimal 14 hari diperlukan."
        )

    y = daily["total_orders"].astype(float)

    last_date = daily["date"].iloc[-1]

    forecast_date = (
        last_date + pd.Timedelta(days=1)
    )

    # Fitur kalender
    features = get_calendar_features(
        forecast_date
    )

    # Fitur trend
    features["trend"] = len(daily)

    # Fitur lag
    features["lag_1"] = y.iloc[-1]
    features["lag_7"] = y.iloc[-7]
    features["lag_14"] = y.iloc[-14]

    # Fitur rolling
    features["rolling_mean_7"] = (
        y.tail(7).mean()
    )

    features["rolling_mean_14"] = (
        y.tail(14).mean()
    )

    features["rolling_std_7"] = (
        y.tail(7).std(ddof=1)
    )

    features["rolling_max_7"] = (
        y.tail(7).max()
    )

    X = pd.DataFrame(
        [features],
        columns=FEATURES
    )

    return X, forecast_date


# =========================================================
# 8. MEMUAT MODEL FINAL
# =========================================================

def load_final_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    artifact = joblib.load(MODEL_PATH)

    if not isinstance(artifact, dict):
        raise ValueError(
            "Format file model tidak sesuai."
        )

    if "model" not in artifact or "metadata" not in artifact:
        raise ValueError(
            "Model tidak memiliki metadata yang diperlukan."
        )

    metadata = artifact["metadata"]

    if metadata["features"] != FEATURES:
        raise ValueError(
            "Urutan fitur tidak cocok dengan model training."
        )

    return artifact["model"], metadata


# =========================================================
# 9. MENJALANKAN FORECASTING
# =========================================================

def generate_forecast():

    # Ambil data dari Supabase
    orders = fetch_all_orders()

    # Agregasi harian
    daily, orders = build_daily_data(orders)

    # Bentuk fitur
    X, forecast_date = build_prediction_features(
        daily
    )

    # Muat model
    model, metadata = load_final_model()

    # Prediksi
    raw_prediction = float(
        model.predict(X)[0]
    )

    # Jumlah pesanan tidak mungkin negatif
    prediction = max(0, raw_prediction)

    # Pembulatan ke jumlah pesanan terdekat
    rounded_prediction = int(
        np.rint(prediction)
    )

    # Ringkasan sumber data
    source_summary = (
        orders["data_source"]
        .value_counts()
        .to_dict()
    )

    return {
        "status": "success",
        "mode": "simulasi",

        "last_data_date": (
            daily["date"].iloc[-1].strftime("%Y-%m-%d")
        ),

        "forecast_date": (
            forecast_date.strftime("%Y-%m-%d")
        ),

        "predicted_orders": rounded_prediction,

        "prediction_raw": round(
            raw_prediction, 4
        ),

        "model_name": metadata["model_name"],

        "training_rows": metadata["training_rows"],

        "data_summary": {
            "total_orders": len(orders),
            "daily_records": len(daily),
            "sources": source_summary
        }
    }
