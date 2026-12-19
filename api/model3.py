import sys
import json
from pathlib import Path
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler

API_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(API_DIR))

from lightweight_models import predict_legacy_duration

SAFETY_BUFFER_HOURS = 24.0


class handler(BaseHTTPRequestHandler):

    def send_json(self, status_code, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send_json(200, {
            "status": "success",
            "service": "LaundryHub Model 3",
            "message": "API is running."
        })

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))

            if content_length <= 0 or content_length > 10000:
                return self.send_json(400, {
                    "status": "error",
                    "message": "Request body tidak valid."
                })

            body = json.loads(
                self.rfile.read(content_length).decode("utf-8")
            )

            required = [
                "received_at",
                "quantity",
                "unit_price",
                "total_amount",
                "service_name"
            ]

            missing = [
                field for field in required
                if field not in body or body[field] is None
            ]

            if missing:
                return self.send_json(400, {
                    "status": "error",
                    "message": f"Field belum lengkap: {', '.join(missing)}"
                })

            received_at = datetime.fromisoformat(
                body["received_at"].replace("Z", "+00:00")
            )

            if received_at.tzinfo is None:
                raise ValueError(
                    "received_at wajib memiliki timezone."
                )

            prediction = predict_legacy_duration(
                received_at=body["received_at"],
                quantity=body["quantity"],
                unit_price=body["unit_price"],
                total_amount=body["total_amount"],
                service_name=body["service_name"]
            )

            predicted_hours = prediction["predicted_duration_hours"]
            operational_hours = predicted_hours + SAFETY_BUFFER_HOURS

            estimated_completed_at = (
                received_at + timedelta(hours=operational_hours)
            )

            self.send_json(200, {
                "status": "success",
                "prediction": {
                    "service_name": prediction["service_name"],
                    "predicted_duration_hours": predicted_hours,
                    "predicted_duration_minutes":
                        prediction["predicted_duration_minutes"],
                    "safety_buffer_hours": SAFETY_BUFFER_HOURS,
                    "operational_duration_hours": operational_hours,
                    "estimated_completed_at":
                        estimated_completed_at.isoformat(),
                    "model": prediction["model"],
                    "experiment": prediction["experiment"]
                },
                "note": (
                    "Estimasi menggunakan prediksi model "
                    "ditambah buffer operasional 24 jam. "
                    "Bukan jaminan waktu penyelesaian."
                )
            })

        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self.send_json(400, {
                "status": "error",
                "message": str(error)
            })

        except Exception:
            self.send_json(500, {
                "status": "error",
                "message": "Terjadi kesalahan pada layanan prediksi."
            })
