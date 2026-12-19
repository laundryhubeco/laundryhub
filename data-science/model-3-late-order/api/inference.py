
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# =========================================================
# 1. PATH DAN MODEL
# =========================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "final_duration_ridge.joblib"
SUPPORTED_SERVICES = {
    "Bed Cover",
    "Cuci Lipat Kiloan",
    "Cuci Sepatu",
    "Cuci Setrika Kiloan",
    "Express Cuci Setrika (24 Jam)",
    "Gordyn",
    "Jaket",
    "Selimut",
    "Setrika Saja",
    "Sprei, Bantal & Guling",
}

FEATURES = [
    "received_hour_sin",
    "received_hour_cos",
    "received_dow_sin",
    "received_dow_cos",
    "log_quantity",
    "log_unit_price",
    "log_total_amount",
    "service_name",
]

_model = None


def load_model():
    global _model

    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model tidak ditemukan: {MODEL_PATH}"
            )

        _model = joblib.load(MODEL_PATH)

    return _model


# =========================================================
# 2. VALIDASI DAN PREPROCESSING
# =========================================================

def build_inference_features(
    received_at,
    quantity,
    unit_price,
    total_amount,
    service_name,
):
    # Validasi timestamp
    timestamp = pd.Timestamp(received_at)

    if pd.isna(timestamp):
        raise ValueError("received_at tidak valid.")

    if timestamp.tzinfo is None:
        raise ValueError(
            "received_at wajib memiliki informasi timezone."
        )

    timestamp = timestamp.tz_convert("UTC")
    received_wib = timestamp.tz_convert("Asia/Jakarta")

    # Validasi angka
    numeric_values = {
        "quantity": quantity,
        "unit_price": unit_price,
        "total_amount": total_amount,
    }

    for name, value in numeric_values.items():
        if isinstance(value, bool):
            raise ValueError(f"{name} harus berupa angka.")

        try:
            numeric_values[name] = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} harus berupa angka.")

        if not np.isfinite(numeric_values[name]):
            raise ValueError(f"{name} harus berupa angka finite.")

    quantity = numeric_values["quantity"]
    unit_price = numeric_values["unit_price"]
    total_amount = numeric_values["total_amount"]

    if quantity <= 0:
        raise ValueError("quantity harus lebih besar dari 0.")

    if unit_price < 0:
        raise ValueError("unit_price tidak boleh negatif.")

    if total_amount < 0:
        raise ValueError("total_amount tidak boleh negatif.")

    # Validasi layanan
    if not isinstance(service_name, str):
        raise ValueError("service_name harus berupa teks.")

    service_name = service_name.strip()

    if service_name not in SUPPORTED_SERVICES:
        raise ValueError(
            f"Layanan '{service_name}' belum didukung model."
        )

    # Fitur waktu WIB
    received_hour = received_wib.hour
    received_dayofweek = received_wib.day_of_week

    # Fitur siklik
    hour_sin = np.sin(
        2 * np.pi * received_hour / 24
    )

    hour_cos = np.cos(
        2 * np.pi * received_hour / 24
    )

    dow_sin = np.sin(
        2 * np.pi * received_dayofweek / 7
    )

    dow_cos = np.cos(
        2 * np.pi * received_dayofweek / 7
    )

    # Transformasi log1p
    features = pd.DataFrame([{
        "received_hour_sin": hour_sin,
        "received_hour_cos": hour_cos,
        "received_dow_sin": dow_sin,
        "received_dow_cos": dow_cos,
        "log_quantity": np.log1p(quantity),
        "log_unit_price": np.log1p(unit_price),
        "log_total_amount": np.log1p(total_amount),
        "service_name": service_name,
    }])

    return features[FEATURES]


# =========================================================
# 3. PREDIKSI DURASI
# =========================================================

def predict_duration(
    received_at,
    quantity,
    unit_price,
    total_amount,
    service_name,
):
    features = build_inference_features(
        received_at=received_at,
        quantity=quantity,
        unit_price=unit_price,
        total_amount=total_amount,
        service_name=service_name,
    )

    model = load_model()

    prediction = float(model.predict(features)[0])

    if not np.isfinite(prediction):
        raise ValueError("Model menghasilkan prediksi tidak valid.")

    if prediction <= 0:
        raise ValueError(
            "Model menghasilkan durasi tidak positif."
        )

    return {
        "predicted_duration_hours": prediction,
        "predicted_duration_minutes": prediction * 60,
        "service_name": service_name,
        "model": "Ridge Regression",
        "experiment": "cyclic_log_combined",
    }
