from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from lightweight_models import (
    predict_legacy_duration,
    predict_model2_duration,
    predict_model3_probability,
)

app = FastAPI(title="LaundryHub Model 3 API")

SAFETY_BUFFER_HOURS = 24.0
WIB = timezone(timedelta(hours=7))


class PredictionRequest(BaseModel):
    received_at: str
    quantity: float
    unit_price: float
    total_amount: float
    service_name: str


class LateOrderRequest(BaseModel):
    received_at: str
    estimated_completed_at: str
    quantity: float = Field(gt=0)
    service_name: str
    customer_previous_orders: int = Field(ge=0)
    customer_previous_late_count: int = Field(ge=0)


def parse_datetime(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Tanggal wajib memiliki timezone.")
    return result


def weekday_wib(value):
    return parse_datetime(value).astimezone(WIB).weekday()


@app.get("/")
@app.get("/predict-duration")
def health():
    return {
        "status": "success",
        "service": "LaundryHub Model 3",
        "message": "API is running.",
    }


@app.post("/")
@app.post("/predict-duration")
def predict_duration(body: PredictionRequest):
    try:
        received_at = parse_datetime(body.received_at)

        prediction = predict_legacy_duration(
            received_at=body.received_at,
            quantity=body.quantity,
            unit_price=body.unit_price,
            total_amount=body.total_amount,
            service_name=body.service_name,
        )

        predicted_hours = prediction["predicted_duration_hours"]
        operational_hours = predicted_hours + SAFETY_BUFFER_HOURS
        estimated_completed_at = received_at + timedelta(
            hours=operational_hours
        )

        return {
            "status": "success",
            "prediction": {
                "service_name": prediction["service_name"],
                "predicted_duration_hours": predicted_hours,
                "predicted_duration_minutes": prediction["predicted_duration_minutes"],
                "safety_buffer_hours": SAFETY_BUFFER_HOURS,
                "operational_duration_hours": operational_hours,
                "estimated_completed_at": estimated_completed_at.isoformat(),
                "model": prediction["model"],
                "experiment": prediction["experiment"],
            },
            "note": (
                "Estimasi menggunakan prediksi model ditambah buffer "
                "operasional 24 jam. Bukan jaminan waktu penyelesaian."
            ),
        }
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan pada layanan prediksi.",
        )


@app.post("/predict-late-order")
def predict_late_order(body: LateOrderRequest):
    try:
        received = parse_datetime(body.received_at).astimezone(WIB)
        estimated = parse_datetime(body.estimated_completed_at).astimezone(WIB)

        if body.customer_previous_late_count > body.customer_previous_orders:
            raise ValueError("Riwayat keterlambatan pelanggan tidak valid.")

        previous_orders = body.customer_previous_orders
        previous_late = body.customer_previous_late_count
        alpha = 5.0
        prior_rate = 0.3209207853757617

        smoothed_late_rate = (
            previous_late + alpha * prior_rate
        ) / (previous_orders + alpha)

        day_of_week = received.weekday()
        is_weekend = int(day_of_week >= 5)
        received_hour = received.hour
        eta_dayofweek = estimated.weekday()

        predicted_duration = predict_model2_duration(
            service_name=body.service_name,
            day_of_week=day_of_week,
            is_weekend=is_weekend,
            received_hour_wib=received_hour,
        )

        estimated_duration_hours = (
            estimated - received
        ).total_seconds() / 3600

        features = {
            "received_hour": received_hour,
            "received_dayofweek": day_of_week,
            "is_weekend": is_weekend,
            "is_late_afternoon": int(received_hour >= 17),
            "eta_dayofweek": eta_dayofweek,
            "quantity": body.quantity,
            "estimated_duration_hours": estimated_duration_hours,
            "customer_previous_orders": previous_orders,
            "customer_previous_late_smoothed": smoothed_late_rate,
            "pred_dur_huber": predicted_duration,
            "service_name": body.service_name,
        }

        probability = predict_model3_probability(features)

        if probability >= 0.38:
            risk_tier = "high"
        elif probability >= 0.32:
            risk_tier = "medium"
        else:
            risk_tier = "low"

        return {
            "status": "success",
            "prediction": {
                "late_probability": probability,
                "late_probability_percent": round(probability * 100, 2),
                "risk_tier": risk_tier,
                "model": "Logistic Regression + HuberRegressor",
                "experimental": True,
                "customer_previous_orders": previous_orders,
            },
            "note": (
                "Prediksi eksperimental. Evaluasi final menghasilkan "
                "ROC-AUC 0.485 dan lift 1.015. Jangan gunakan sebagai "
                "satu-satunya dasar keputusan operasional."
            ),
        }
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan pada layanan prediksi keterlambatan.",
        )
