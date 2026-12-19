
import json
import os
import sys
import urllib.request
import urllib.error

from pathlib import Path
from uuid import UUID
from zoneinfo import ZoneInfo
from http.server import BaseHTTPRequestHandler

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
API_DIR = Path(__file__).resolve().parent

load_dotenv(ROOT / ".env")

sys.path.insert(0, str(API_DIR))

from lightweight_models import (
    predict_model2_duration,
    predict_model3_probability,
)


WIB = ZoneInfo("Asia/Jakarta")
BAYESIAN_ALPHA = 5.0

PARAMETERS_PATH = API_DIR / "model_parameters.json"
CONFIG_PATH = API_DIR / "final_model_config.json"


def load_config():
    if not PARAMETERS_PATH.exists() or not CONFIG_PATH.exists():
        raise FileNotFoundError("Konfigurasi model tidak ditemukan.")

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_env(name, fallback=None):
    value = os.environ.get(name) or fallback

    if not value:
        raise RuntimeError(
            f"Environment variable {name} belum dikonfigurasi."
        )

    return value


def verify_supabase_user(access_token):
    if not access_token:
        raise PermissionError("Token autentikasi diperlukan.")

    supabase_url = get_env(
        "SUPABASE_URL",
        os.environ.get("VITE_SUPABASE_URL")
    )

    publishable_key = get_env(
        "SUPABASE_PUBLISHABLE_KEY",
        os.environ.get("VITE_SUPABASE_PUBLISHABLE_KEY")
    )

    request = urllib.request.Request(
        supabase_url.rstrip("/") + "/auth/v1/user",
        headers={
            "apikey": publishable_key,
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
        },
        method="GET",
    )

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            user = json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError:
        raise PermissionError(
            "Sesi login tidak valid atau sudah berakhir."
        )

    except Exception:
        raise PermissionError(
            "Tidak dapat memverifikasi sesi login."
        )

    user_id = user.get("id")

    if not user_id:
        raise PermissionError("Identitas pengguna tidak valid.")

    return user_id


def get_order_features(order_id, user_id):

    # Validasi dan normalisasi UUID pesanan
    try:
        order_id = str(UUID(str(order_id)))

    except (ValueError, TypeError, AttributeError):
        raise ValueError("ID pesanan tidak valid.")

    database_url = get_env("DATABASE_URL")

    with psycopg.connect(
        database_url,
        connect_timeout=15,
        row_factory=dict_row,
    ) as connection:

        with connection.cursor() as cursor:

            # 1. Memastikan pengguna terdaftar sebagai owner
            cursor.execute(
                """
                SELECT role::text AS role
                FROM profiles
                WHERE id = %s
                """,
                (user_id,),
            )

            profile = cursor.fetchone()

            if (
                not profile
                or profile["role"].lower() != "owner"
            ):
                raise PermissionError(
                    "Fitur prediksi risiko hanya tersedia untuk owner."
                )

            # 2. Mengambil data pesanan
            cursor.execute(
                """
                SELECT
                    id,
                    customer_id,
                    received_at,
                    estimated_completed_at,
                    status::text AS status
                FROM orders
                WHERE id = %s::uuid
                """,
                (order_id,),
            )

            order = cursor.fetchone()

            if not order:
                raise LookupError("Pesanan tidak ditemukan.")

            if (
                order["customer_id"] is None
                or order["received_at"] is None
                or order["estimated_completed_at"] is None
            ):
                raise ValueError(
                    "Pesanan belum memiliki data pelanggan, waktu diterima, "
                    "atau estimasi selesai."
                )

            # 3. Mengambil informasi item pesanan
            cursor.execute(
                """
                SELECT
                    COALESCE(SUM(quantity), 0) AS quantity,
                    (
                        SELECT service_name_snapshot
                        FROM order_items
                        WHERE order_id = %s::uuid
                        ORDER BY id
                        LIMIT 1
                    ) AS service_name
                FROM order_items
                WHERE order_id = %s::uuid
                """,
                (order_id, order_id),
            )

            items = cursor.fetchone()

            if not items or not items["service_name"]:
                raise ValueError(
                    "Item atau nama layanan pesanan tidak ditemukan."
                )

            # 4. Mengambil riwayat pesanan pelanggan
            cursor.execute(
                """
                SELECT
                    COUNT(*) AS previous_orders,
                    COUNT(*) FILTER (
                        WHERE completed_at > estimated_completed_at
                    ) AS previous_late_orders
                FROM orders
                WHERE customer_id = %s
                  AND completed_at IS NOT NULL
                  AND estimated_completed_at IS NOT NULL
                  AND completed_at < %s
                """,
                (
                    order["customer_id"],
                    order["received_at"],
                ),
            )

            history = cursor.fetchone()

    return order, items, history


def predict(order_id, user_id):

    config = load_config()

    order, items, history = get_order_features(
        order_id,
        user_id,
    )

    received_at = order["received_at"]
    eta_at = order["estimated_completed_at"]

    if received_at.tzinfo is None or eta_at.tzinfo is None:
        raise ValueError(
            "Timestamp pesanan harus memiliki timezone."
        )

    received_wib = received_at.astimezone(WIB)
    eta_wib = eta_at.astimezone(WIB)

    weekday = received_wib.weekday()
    received_hour = received_wib.hour

    is_weekend = int(weekday >= 5)

    quantity = float(items["quantity"])
    service_name = str(items["service_name"])

    estimated_duration_hours = (
        eta_at - received_at
    ).total_seconds() / 3600.0

    if estimated_duration_hours <= 0:
        raise ValueError(
            "Durasi estimasi pesanan harus lebih dari nol."
        )

    # Prediksi estimasi durasi menggunakan Model 2
    predicted_duration = predict_model2_duration(
        service_name=service_name,
        day_of_week=weekday,
        is_weekend=is_weekend,
        received_hour_wib=received_hour,
    )

    # Riwayat keterlambatan pelanggan
    previous_orders = int(history["previous_orders"])
    previous_late = int(history["previous_late_orders"])

    prior_late_rate = float(
        config["train_prior_late_rate"]
    )

    smoothed_late_rate = (
        previous_late + BAYESIAN_ALPHA * prior_late_rate
    ) / (previous_orders + BAYESIAN_ALPHA)

    # Fitur untuk Model 3
    model3_features = {
        "received_hour": received_hour,
        "received_dayofweek": weekday,
        "is_weekend": is_weekend,
        "is_late_afternoon": int(received_hour >= 17),
        "eta_dayofweek": eta_wib.weekday(),
        "quantity": quantity,
        "estimated_duration_hours": estimated_duration_hours,
        "customer_previous_orders": previous_orders,
        "customer_previous_late_smoothed": smoothed_late_rate,
        "pred_dur_huber": predicted_duration,
        "service_name": service_name,
    }

    # Prediksi probabilitas keterlambatan
    probability = predict_model3_probability(
        model3_features
    )

    threshold_high = float(config["threshold_high"])
    threshold_medium = float(config["threshold_medium"])

    if probability >= threshold_high:
        risk_tier = "high"

    elif probability >= threshold_medium:
        risk_tier = "medium"

    else:
        risk_tier = "low"

    return {
        "order_id": str(order["id"]),
        "status": order["status"],
        "service_name": service_name,
        "predicted_late_probability": round(probability, 6),
        "predicted_late_percentage": round(probability * 100, 2),
        "risk_tier": risk_tier,
        "predicted_duration_hours": round(predicted_duration, 2),
        "customer_previous_orders": previous_orders,
        "model": config["model_name"],
        "experimental": True,
        "warning": (
            "Fitur eksperimental dengan keterbatasan akurasi. "
            "Prediksi hanya sebagai informasi pendukung monitoring, "
            "bukan keputusan operasional atau jaminan keterlambatan."
        ),
    }


class handler(BaseHTTPRequestHandler):

    def send_json(self, status_code, payload):

        body = json.dumps(
            payload,
            ensure_ascii=False,
        ).encode("utf-8")

        self.send_response(status_code)

        self.send_header(
            "Content-Type",
            "application/json; charset=utf-8",
        )

        self.send_header(
            "Content-Length",
            str(len(body)),
        )

        self.send_header(
            "Cache-Control",
            "no-store",
        )

        self.send_header(
            "X-Content-Type-Options",
            "nosniff",
        )

        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):

        self.send_json(
            200,
            {
                "status": "success",
                "service": "LaundryHub Experimental Late Risk API",
                "message": "API is running.",
            },
        )

    def do_POST(self):

        try:
            # 1. Memeriksa token autentikasi
            authorization = self.headers.get(
                "Authorization",
                "",
            )

            if not authorization.startswith("Bearer "):
                return self.send_json(
                    401,
                    {
                        "status": "error",
                        "message": "Token autentikasi diperlukan.",
                    },
                )

            access_token = authorization[len("Bearer "):].strip()

            if not access_token:
                return self.send_json(
                    401,
                    {
                        "status": "error",
                        "message": "Token autentikasi diperlukan.",
                    },
                )

            # 2. Memeriksa ukuran request
            content_length = int(
                self.headers.get("Content-Length", 0)
            )

            if content_length <= 0 or content_length > 5000:
                return self.send_json(
                    400,
                    {
                        "status": "error",
                        "message": "Request body tidak valid.",
                    },
                )

            # 3. Membaca JSON
            body = json.loads(
                self.rfile.read(content_length).decode("utf-8")
            )

            if not isinstance(body, dict):
                return self.send_json(
                    400,
                    {
                        "status": "error",
                        "message": "Format request tidak valid.",
                    },
                )

            order_id = body.get("order_id")

            if (
                not isinstance(order_id, str)
                or not order_id.strip()
            ):
                return self.send_json(
                    400,
                    {
                        "status": "error",
                        "message": "order_id wajib diisi.",
                    },
                )

            # 4. Memverifikasi pengguna ke Supabase Auth
            user_id = verify_supabase_user(access_token)

            # 5. Menjalankan prediksi
            result = predict(
                order_id.strip(),
                user_id,
            )

            return self.send_json(
                200,
                {
                    "status": "success",
                    "prediction": result,
                },
            )

        except PermissionError as error:

            return self.send_json(
                403,
                {
                    "status": "error",
                    "message": str(error),
                },
            )

        except LookupError as error:

            return self.send_json(
                404,
                {
                    "status": "error",
                    "message": str(error),
                },
            )

        except (
            ValueError,
            TypeError,
            json.JSONDecodeError,
            UnicodeDecodeError,
        ) as error:

            return self.send_json(
                400,
                {
                    "status": "error",
                    "message": str(error),
                },
            )

        except Exception as error:

            print(
                "Late risk API error:",
                repr(error),
            )

            return self.send_json(
                500,
                {
                    "status": "error",
                    "message": (
                        "Terjadi kesalahan pada layanan prediksi risiko."
                    ),
                },
            )
