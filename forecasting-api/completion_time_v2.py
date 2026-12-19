from datetime import datetime
from pathlib import Path
import math

import pandas as pd
from model_inference import predict_completion

BASE_DIR = Path(__file__).resolve().parent
TIMEZONE = "Asia/Jakarta"
MAX_ITEMS = 20
MAX_QUANTITY_SANITY = 200

# ASUMSI KAPASITAS (PLACEHOLDER, bukan hasil data dan belum dikonfirmasi
# pemilik laundry). Ganti dua angka ini kalau angka asli sudah ada.
CAPACITY_RULE = {
    "batch_kg": 10.0,
    "extra_hours_per_batch": 3.0,
    "services": {
        "Cuci Lipat Kiloan", "Cuci Setrika Kiloan",
        "Express Cuci Setrika (24 Jam)", "Setrika Saja", "Gordyn",
    },
}


def _capacity_extra(service_name, quantity):
    if service_name not in CAPACITY_RULE["services"]:
        return 0.0
    batches = math.ceil(quantity / CAPACITY_RULE["batch_kg"])
    return max(0, batches - 1) * CAPACITY_RULE["extra_hours_per_batch"]

# Nama layanan di aplikasi -> nama layanan di data latih.
# Ini ASUMSI pemetaan, bukan hasil data. Ubah di sini kalau pemilik laundry
# memberi tahu padanan yang benar.
SERVICE_ALIASES = {
    "Laundry Express": "Express Cuci Setrika (24 Jam)",
    "Laundry Reguler": "Cuci Setrika Kiloan",
}
FEATURES = ["service_name", "day_of_week", "is_weekend", "received_hour_wib"]

MODEL = predict_completion
LOAD_ERROR = None

META = {
    "features": FEATURES,
    "services": {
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
    },
    "supported_quantity": {
        "Bed Cover": {"min": 1, "max": 4},
        "Cuci Lipat Kiloan": {"min": 1, "max": 15},
        "Cuci Sepatu": {"min": 1, "max": 4},
        "Cuci Setrika Kiloan": {"min": 1, "max": 13},
        "Express Cuci Setrika (24 Jam)": {"min": 1, "max": 15},
        "Gordyn": {"min": 2, "max": 10},
        "Jaket": {"min": 1, "max": 4},
        "Selimut": {"min": 1, "max": 3},
        "Setrika Saja": {"min": 1, "max": 13.5},
        "Sprei, Bantal & Guling": {"min": 1, "max": 4},
    },
    "operating_hours_wib": {
        "min": 7,
        "max": 20,
    },
    "interval_80": {
        "lower_offset_hours": -7.27,
        "upper_offset_hours": 16.144,
    },
}

class CompletionTimeUnavailable(Exception):
    """Model 2 tidak bisa dipakai karena gagal dimuat."""


def is_available():
    return MODEL is not None


def _parse_received_at(received_at):
    if isinstance(received_at, datetime):
        ts = pd.Timestamp(received_at)
    elif isinstance(received_at, str) and received_at.strip():
        try:
            ts = pd.Timestamp(received_at.strip())
        except (ValueError, TypeError):
            raise ValueError("Format waktu penerimaan pesanan tidak valid.")
    else:
        raise ValueError("Waktu penerimaan pesanan harus diisi.")
    if pd.isna(ts):
        raise ValueError("Format waktu penerimaan pesanan tidak valid.")
    if ts.tzinfo is None:
        raise ValueError(
            "Waktu penerimaan harus menyertakan zona waktu, "
            "misalnya 2026-12-15T14:00:00+07:00."
        )
    ts = ts.tz_convert(TIMEZONE)
    lo = META["operating_hours_wib"]["min"]
    hi = META["operating_hours_wib"]["max"]
    if not lo <= ts.hour <= hi:
        raise ValueError(
            "Waktu penerimaan di luar jam operasional yang didukung data "
            f"({lo:02d}.00-{hi:02d}.59 WIB)."
        )
    return ts


def _validate_items(items):
    if not isinstance(items, list) or not items:
        raise ValueError("Minimal satu layanan harus diisi.")
    if len(items) > MAX_ITEMS:
        raise ValueError(f"Maksimal {MAX_ITEMS} layanan per pesanan.")
    clean = []
    warnings = []
    mapping = []
    for item in items:
        name = item.get("service_name") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Jenis layanan harus diisi.")
        name = name.strip()
        requested = name
        name = SERVICE_ALIASES.get(name, name)
        if name not in META["services"]:
            raise ValueError(f"Layanan '{requested}' belum tersedia dalam model.")
        if name != requested:
            mapping.append(
                f"Layanan '{requested}' diperlakukan sebagai '{name}' "
                "(asumsi pemetaan nama)."
            )
        try:
            qty = float(item.get("quantity"))
        except (TypeError, ValueError):
            raise ValueError(f"Jumlah untuk '{name}' harus berupa angka.")
        if not math.isfinite(qty) or qty <= 0:
            raise ValueError(f"Jumlah untuk '{name}' harus lebih dari 0.")
        if qty > MAX_QUANTITY_SANITY:
            raise ValueError(
                f"Jumlah {qty:g} untuk '{requested}' tidak masuk akal "
                f"(maksimal {MAX_QUANTITY_SANITY})."
            )
        hi = META["supported_quantity"][name]["max"]
        if qty > hi:
            warnings.append(
                f"Jumlah {qty:g} untuk '{requested}' di luar data latih "
                f"(maksimal {hi:g})."
            )
        clean.append({"service_name": name, "requested_name": requested, "quantity": qty})
    return clean, warnings, mapping


def estimate_completion(items, received_at):
    if MODEL is None:
        raise CompletionTimeUnavailable(
            "Layanan prediksi waktu penyelesaian sedang tidak tersedia."
        )
    ts = _parse_received_at(received_at)
    clean, warnings, mapping = _validate_items(items)
    rows = pd.DataFrame([{
        "service_name": i["service_name"],
        "day_of_week": ts.day_of_week,
        "is_weekend": int(ts.day_of_week >= 5),
        "received_hour_wib": ts.hour,
    } for i in clean])
    if warnings:
        # Opsi B: di atas batas data tidak ada angka, karena data simulasi
        # tidak memuat hubungan jumlah-durasi.
        return {
            "predicted_hours": None,
            "predicted_days": None,
            "range_80_hours": None,
            "out_of_range": True,
            "basis": "di_luar_data",
            "validated_by_data": False,
            "items": [
                {"service_name": i["requested_name"], "mapped_to": i["service_name"],
                 "quantity": i["quantity"], "predicted_hours": None}
                for i in clean
            ],
            "notes": [
                "Jumlah di luar data latih, jadi perkiraan tidak diberikan. "
                "Konfirmasi estimasi ke pemilik laundry.",
            ] + mapping,
            "warnings": warnings,
            "model_version": "v2",
        }
    preds = [
        float(predict_completion(
            row["service_name"],
            int(row["day_of_week"]),
            int(row["is_weekend"]),
            int(row["received_hour_wib"]),
        ))
        for row in rows.to_dict(orient="records")
    ]
    if not all(math.isfinite(p) for p in preds):
        raise RuntimeError("Model menghasilkan prediksi yang tidak valid.")
    extras = [_capacity_extra(i["service_name"], i["quantity"]) for i in clean]
    preds_adj = [p + e for p, e in zip(preds, extras)]
    point = max(0.0, max(preds_adj))
    low = max(0.0, point + META["interval_80"]["lower_offset_hours"])
    high = point + META["interval_80"]["upper_offset_hours"]
    multi = len(clean) > 1
    notes = [
        "Ini perkiraan, bukan jaminan. Model dilatih pada data simulasi.",
        "Jumlah hanya dipakai untuk memeriksa rentang data, bukan sebagai "
        "faktor prediksi, karena data tidak memuat hubungan jumlah-durasi.",
    ]
    if multi:
        notes.append(
            "Pesanan lebih dari satu layanan: waktu diasumsikan mengikuti "
            "layanan terlama (dikerjakan paralel). Asumsi ini belum bisa "
            "diuji dengan data karena data tidak memuat pesanan multi-layanan."
        )
    return {
        "predicted_hours": round(point, 1),
        "predicted_days": round(point / 24, 1),
        "range_80_hours": [round(low, 1), round(high, 1)],
        "basis": "aturan_operasional_layanan_terlama" if multi else "model_ml",
        "validated_by_data": not multi,
        "items": [
            {"service_name": i["requested_name"], "mapped_to": i["service_name"],
             "quantity": i["quantity"], "model_hours": round(p, 1),
             "capacity_extra_hours": round(e, 1), "predicted_hours": round(p + e, 1)}
            for i, p, e in zip(clean, preds, extras)
        ],
        "notes": notes + mapping + (
            [
                "Tambahan waktu karena jumlah besar memakai asumsi kapasitas "
                f"(placeholder: {CAPACITY_RULE['batch_kg']:g} kg per batch, "
                f"+{CAPACITY_RULE['extra_hours_per_batch']:g} jam per batch), "
                "hanya asumsi."
            ] if any(e > 0 for e in extras) else []
        ),
        "capacity_rule": {
            "batch_kg": CAPACITY_RULE["batch_kg"],
            "extra_hours_per_batch": CAPACITY_RULE["extra_hours_per_batch"],
            "confirmed": False,
        },
        "warnings": warnings,
        "out_of_range": False,
        "model_version": "v2",
    }
