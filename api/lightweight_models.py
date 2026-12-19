import json
import math
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo


PARAMETERS_PATH = Path(__file__).resolve().parent / "model_parameters.json"

SUPPORTED_SERVICES = [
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
]


@lru_cache(maxsize=1)
def load_parameters():
    with PARAMETERS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def _scale(values, config):
    result = []

    for value, mean, scale in zip(
        values, config["mean"], config["scale"]
    ):
        if value is None:
            value = config["imputer"][len(result)]

        result.append((float(value) - mean) / scale)

    return result


def _one_hot(value, config):
    if value is None:
        value = config.get("imputer")

        if isinstance(value, list):
            value = value[0]

    categories = config["categories"][0]
    return [1.0 if value == category else 0.0 for category in categories]


def _linear_prediction(values, config):
    coefficients = config["coefficients"]

    if len(values) != len(coefficients):
        raise ValueError(
            f"Jumlah fitur ({len(values)}) tidak sesuai "
            f"dengan koefisien ({len(coefficients)})."
        )

    return config["intercept"] + sum(
        value * coefficient
        for value, coefficient in zip(values, coefficients)
    )


def predict_legacy_duration(
    received_at,
    quantity,
    unit_price,
    total_amount,
    service_name,
):
    if isinstance(received_at, str):
        timestamp = datetime.fromisoformat(
            received_at.replace("Z", "+00:00")
        )
    else:
        timestamp = received_at

    if timestamp.tzinfo is None:
        raise ValueError("received_at wajib memiliki informasi timezone.")

    received_wib = timestamp.astimezone(ZoneInfo("Asia/Jakarta"))

    numeric = {
        "quantity": quantity,
        "unit_price": unit_price,
        "total_amount": total_amount,
    }

    for name, value in numeric.items():
        if isinstance(value, bool):
            raise ValueError(f"{name} harus berupa angka.")

        try:
            numeric[name] = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} harus berupa angka.")

        if not math.isfinite(numeric[name]):
            raise ValueError(f"{name} harus berupa angka finite.")

    quantity = numeric["quantity"]
    unit_price = numeric["unit_price"]
    total_amount = numeric["total_amount"]

    if quantity <= 0:
        raise ValueError("quantity harus lebih besar dari 0.")
    if unit_price < 0:
        raise ValueError("unit_price tidak boleh negatif.")
    if total_amount < 0:
        raise ValueError("total_amount tidak boleh negatif.")
    if not isinstance(service_name, str):
        raise ValueError("service_name harus berupa teks.")

    service_name = service_name.strip()

    if service_name not in SUPPORTED_SERVICES:
        raise ValueError(f"Layanan '{service_name}' belum didukung model.")

    hour = received_wib.hour
    dow = received_wib.weekday()

    raw_numeric = [
        math.sin(2 * math.pi * hour / 24),
        math.cos(2 * math.pi * hour / 24),
        math.sin(2 * math.pi * dow / 7),
        math.cos(2 * math.pi * dow / 7),
        math.log1p(quantity),
        math.log1p(unit_price),
        math.log1p(total_amount),
    ]

    config = load_parameters()["legacy_duration"]

    numeric_features = _scale(raw_numeric, config["numeric"])
    categorical_features = _one_hot(service_name, config["categorical"])

    prediction = _linear_prediction(
        numeric_features + categorical_features,
        config,
    )

    if not math.isfinite(prediction):
        raise ValueError("Model menghasilkan prediksi tidak valid.")
    if prediction <= 0:
        raise ValueError("Model menghasilkan durasi tidak positif.")

    return {
        "predicted_duration_hours": prediction,
        "predicted_duration_minutes": prediction * 60,
        "service_name": service_name,
        "model": "Ridge Regression",
        "experiment": "cyclic_log_combined",
    }


def predict_model2_duration(
    service_name,
    day_of_week,
    is_weekend,
    received_hour_wib,
):
    config = load_parameters()["model2_huber"]

    categorical = _one_hot(service_name, config["categorical"])
    numeric = [
        (float(value) - mean) / scale
        for value, mean, scale in zip(
            [day_of_week, is_weekend, received_hour_wib],
            config["numeric"]["mean"],
            config["numeric"]["scale"],
        )
    ]

    return _linear_prediction(categorical + numeric, config)


def predict_model3_probability(features):
    config = load_parameters()["model3_logreg"]

    numeric_names = [
        "received_hour",
        "received_dayofweek",
        "is_weekend",
        "is_late_afternoon",
        "eta_dayofweek",
        "quantity",
        "estimated_duration_hours",
        "customer_previous_orders",
        "customer_previous_late_smoothed",
        "pred_dur_huber",
    ]

    raw_numeric = [features.get(name) for name in numeric_names]
    numeric = _scale(raw_numeric, config["numeric"])

    categorical = _one_hot(
        features.get("service_name"),
        config["categorical"],
    )

    logit = _linear_prediction(numeric + categorical, config)

    if logit >= 0:
        probability = 1.0 / (1.0 + math.exp(-logit))
    else:
        exp_value = math.exp(logit)
        probability = exp_value / (1.0 + exp_value)

    return probability
