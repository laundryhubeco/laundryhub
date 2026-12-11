
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
import os

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from supabase import create_client


# ==================================================
# 1. KONFIGURASI PROJECT
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_DIR / ".env")

MODEL_DIR = Path(__file__).resolve().parent / "models"

RIDGE_PATH = MODEL_DIR / "order_forecasting_ridge_final.joblib"
WEIGHTED_PATH = MODEL_DIR / "order_forecasting_weighted_ridge_final.joblib"

TIMEZONE = "Asia/Jakarta"
PAGE_SIZE = 1000

app = FastAPI(
    title="LaundryHub Order Forecasting API",
    description="API prediksi jumlah pesanan LaundryHub - Mode Simulasi",
    version="1.0.0"
)


# ==================================================
# 2. LOAD MODEL FINAL
# ==================================================

ridge_artifact = joblib.load(RIDGE_PATH)
weighted_artifact = joblib.load(WEIGHTED_PATH)

ridge_model = ridge_artifact["model"]
weighted_model = weighted_artifact["model"]

FEATURES = ridge_artifact["metadata"]["features"]

if FEATURES != weighted_artifact["metadata"]["features"]:
    raise ValueError("Daftar fitur kedua model tidak sama!")


# ==================================================
# 3. KONEKSI SUPABASE
# ==================================================

def get_supabase():
    supabase_url = os.getenv("VITE_SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_SECRET_KEY")

    if not supabase_url or not supabase_key:
        raise RuntimeError(
            "VITE_SUPABASE_URL atau SUPABASE_SECRET_KEY belum tersedia."
        )

    return create_client(supabase_url, supabase_key)


# ==================================================
# 4. AMBIL SELURUH DATA ORDERS
# ==================================================

def fetch_orders():
    supabase = get_supabase()

    all_orders = []
    start = 0

    while True:
        response = (
            supabase.table("orders")
            .select("id, order_code, received_at")
            .order("received_at")
            .range(start, start + PAGE_SIZE - 1)
            .execute()
        )

        rows = response.data or []
        all_orders.extend(rows)

        if len(rows) < PAGE_SIZE:
            break

        start += PAGE_SIZE

    if not all_orders:
        raise ValueError("Belum ada data pesanan di tabel orders.")

    return pd.DataFrame(all_orders)


# ==================================================
# 5. PERSIAPAN DATA HARIAN
# ==================================================

def prepare_daily_data(df):

    df = df.dropna(subset=["received_at"]).copy()

    if df.empty:
        raise ValueError("Tidak ada data pesanan dengan received_at valid.")

    # Konversi waktu UTC ke WIB
    df["local_date"] = (
        pd.to_datetime(
            df["received_at"],
            utc=True,
            format="mixed"
        )
        .dt.tz_convert(TIMEZONE)
        .dt.date
    )

    # Batas data sampai kemarin berdasarkan waktu WIB
    local_today = datetime.now(ZoneInfo(TIMEZONE)).date()
    cutoff_date = local_today - timedelta(days=1)

    df = df[df["local_date"] <= cutoff_date].copy()

    if df.empty:
        raise ValueError("Belum ada data pesanan sampai kemarin.")

    # Identifikasi asal data
    def identify_source(order_code):
        code = str(order_code or "")

        if code.startswith("SYN-LH-"):
            return "synthetic"
        elif code.startswith("LH-"):
            return "web"
        else:
            return "historical"

    df["data_source"] = df["order_code"].apply(identify_source)

    # Hitung jumlah pesanan per tanggal
    daily = (
        df.groupby("local_date")
        .size()
        .rename("total_orders")
        .to_frame()
    )

    # Lengkapi tanggal kosong sampai kemarin
    full_dates = pd.date_range(
        start=daily.index.min(),
        end=cutoff_date,
        freq="D"
    ).date

    daily = daily.reindex(full_dates, fill_value=0)
    daily.index.name = "date"
    daily["total_orders"] = daily["total_orders"].astype(int)

    source_counts = (
        df["data_source"]
        .value_counts()
        .reindex(["historical", "synthetic", "web"], fill_value=0)
        .to_dict()
    )

    return daily, source_counts
# ==================================================
# 6. FEATURE ENGINEERING UNTUK PREDIKSI
# ==================================================

def create_next_day_features(daily):

    if len(daily) < 14:
        raise ValueError("Data minimal 14 hari diperlukan untuk prediksi.")

    target_date = daily.index[-1] + timedelta(days=1)

    history = daily["total_orders"]

    # Fitur kalender
    day_of_week = target_date.weekday()

    is_weekend = int(day_of_week >= 5)
    is_month_start = int(target_date.day <= 5)
    month = target_date.month

    # Kalender libur yang digunakan saat training
    idul_fitri = date(2026, 3, 20)

    libur_dates = {
        idul_fitri + timedelta(days=i)
        for i in range(2)
    }

    pre_lebaran_dates = {
        idul_fitri - timedelta(days=i)
        for i in range(1, 15)
    }

    is_holiday_closed = int(target_date in libur_dates)
    is_pre_lebaran = int(target_date in pre_lebaran_dates)

    # Fitur historis
    features = {
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "is_month_start": is_month_start,
        "month": month,
        "is_holiday_closed": is_holiday_closed,
        "is_pre_lebaran": is_pre_lebaran,
        "trend": len(daily),
        "lag_1": int(history.iloc[-1]),
        "lag_7": int(history.iloc[-7]),
        "rolling_mean_7": float(history.tail(7).mean()),
        "lag_14": int(history.iloc[-14]),
        "rolling_mean_14": float(history.tail(14).mean()),
        "rolling_std_7": float(history.tail(7).std()),
        "rolling_max_7": int(history.tail(7).max()),
    }

    feature_df = pd.DataFrame(
        [[features[name] for name in FEATURES]],
        columns=FEATURES
    )

    return target_date, features, feature_df


# ==================================================
# 7. ENDPOINT HEALTH CHECK
# ==================================================

@app.get("/health")
def health_check():

    return {
        "status": "running",
        "project": "LaundryHub",
        "mode": "simulasi",
        "model": "Ridge Baseline"
    }


# ==================================================
# 8. ENDPOINT PREDIKSI
# ==================================================

@app.get("/forecast/next-day")
def forecast_next_day():

    try:
        # Ambil data langsung dari Supabase
        orders = fetch_orders()

        # Persiapkan data harian
        daily, source_counts = prepare_daily_data(orders)

        # Buat 14 fitur untuk tanggal berikutnya
        forecast_date, features, feature_df = (
            create_next_day_features(daily)
        )

        # Prediksi menggunakan kedua model
        ridge_raw = float(ridge_model.predict(feature_df)[0])
        weighted_raw = float(weighted_model.predict(feature_df)[0])

        # Jumlah pesanan tidak boleh negatif
        ridge_prediction = max(0, int(round(ridge_raw)))
        weighted_prediction = max(0, int(round(weighted_raw)))

        return {
            "status": "success",
            "mode": "simulasi",
            "model_utama": "Ridge Baseline",
            "data_through_date": str(daily.index[-1]),
            "forecast_date": str(forecast_date),
            "history_days": len(daily),
            "total_orders": int(orders.shape[0]),
            "orders_by_source": source_counts,
            "prediction": {
                "ridge_raw": round(ridge_raw, 3),
                "ridge": ridge_prediction,
                "weighted_ridge_raw": round(weighted_raw, 3),
                "weighted_ridge": weighted_prediction
            },
            "features": features
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
