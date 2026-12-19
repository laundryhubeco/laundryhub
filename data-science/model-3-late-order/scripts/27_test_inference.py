
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.inference import (
    build_inference_features,
    predict_duration,
)


print("===== TEST INFERENCE FEATURES =====")

features = build_inference_features(
    received_at="2026-12-19T09:30:00+07:00",
    quantity=3,
    unit_price=15000,
    total_amount=45000,
    service_name="Cuci Setrika Kiloan",
)

print(features.to_string(index=False))

print("\n===== TEST MODEL PREDICTION =====")

result = predict_duration(
    received_at="2026-12-19T09:30:00+07:00",
    quantity=3,
    unit_price=15000,
    total_amount=45000,
    service_name="Cuci Setrika Kiloan",
)

for key, value in result.items():
    print(f"{key}: {value}")

print("\n===== TEST INVALID INPUT =====")

try:
    predict_duration(
        received_at="2026-12-19T09:30:00+07:00",
        quantity=0,
        unit_price=15000,
        total_amount=0,
        service_name="Cuci Setrika Kiloan",
    )
except ValueError as exc:
    print("Invalid input berhasil ditolak:", exc)

print("\nInference test selesai.")
