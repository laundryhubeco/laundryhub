
from datetime import datetime, timedelta

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from inference import load_model, predict_duration


# Buffer sementara untuk mengurangi risiko estimasi terlalu cepat.
# Dapat dikalibrasi ulang setelah tersedia data operasional aktual.
SAFETY_BUFFER_HOURS = 24.0


app = FastAPI(
    title="LaundryHub Model 3 API",
    description="API perhitungan waktu penyelesaian pesanan laundry.",
    version="1.1.0",
)


class DurationPredictionRequest(BaseModel):
    received_at: datetime
    quantity: float = Field(gt=0)
    unit_price: float = Field(ge=0)
    total_amount: float = Field(ge=0)
    service_name: str = Field(min_length=1)


@app.get("/")
def root():
    return {
        "message": "LaundryHub Model 3 API is running",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    try:
        load_model()

        return {
            "status": "healthy",
            "model": "Ridge Regression",
            "experiment": "cyclic_log_combined",
            "safety_buffer_hours": SAFETY_BUFFER_HOURS,
        }

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Model belum tersedia atau gagal dimuat.",
        )


@app.post("/predict-duration")
def predict(request: DurationPredictionRequest):
    try:
        if request.received_at.tzinfo is None:
            raise ValueError(
                "received_at harus menyertakan informasi zona waktu."
            )

        result = predict_duration(
            received_at=request.received_at.isoformat(),
            quantity=request.quantity,
            unit_price=request.unit_price,
            total_amount=request.total_amount,
            service_name=request.service_name,
        )

        # Durasi asli hasil model.
        predicted_duration_hours = float(
            result["predicted_duration_hours"]
        )

        # Waktu selesai operasional dengan buffer.
        operational_duration_hours = (
            predicted_duration_hours + SAFETY_BUFFER_HOURS
        )

        estimated_completed_at = (
            request.received_at
            + timedelta(hours=operational_duration_hours)
        )

        return {
            "success": True,
            "prediction": {
                "service_name": result["service_name"],

                # Hasil asli model, tanpa buffer.
                "predicted_duration_hours": round(
                    predicted_duration_hours, 2
                ),
                "predicted_duration_minutes": round(
                    predicted_duration_hours * 60, 2
                ),

                # Informasi pengaman.
                "safety_buffer_hours": SAFETY_BUFFER_HOURS,

                # Durasi yang digunakan untuk jadwal operasional.
                "operational_duration_hours": round(
                    operational_duration_hours, 2
                ),

                # Waktu selesai yang ditampilkan aplikasi.
                "estimated_completed_at": (
                    estimated_completed_at.isoformat()
                ),
            },
            "model": result["model"],
            "experiment": result["experiment"],
            "note": (
                "Waktu penyelesaian menggunakan hasil model "
                "ditambah buffer operasional sementara 24 jam. "
                "Waktu tetap perlu disesuaikan dengan kondisi "
                "operasional laundry."
            ),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="File model belum tersedia.",
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan saat memproses prediksi.",
        )
