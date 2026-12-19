
from pathlib import Path
import json
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FINAL_DIR = (
    ROOT / "experiments" / "duration_regression" / "final_test_22"
)

MODEL_PATH = FINAL_DIR / "models" / "final_duration_ridge.joblib"
CONFIG_PATH = FINAL_DIR / "models" / "final_model_config.json"

model = joblib.load(MODEL_PATH)

with open(CONFIG_PATH, encoding="utf-8") as f:
    config = json.load(f)

print("===== 1. FINAL MODEL CONFIGURATION =====")
print(json.dumps(config, indent=4, ensure_ascii=False))

print("\n===== 2. PIPELINE STRUCTURE =====")

for step_name, step_object in model.named_steps.items():
    print(f"\nStep: {step_name}")
    print("Class:", type(step_object).__name__)

    if hasattr(step_object, "get_params"):
        params = step_object.get_params(deep=False)
        print("Parameters:", params)

print("\n===== 3. INPUT FEATURE SCHEMA =====")

if hasattr(model, "feature_names_in_"):
    feature_names = list(model.feature_names_in_)
    print("Input features:")
    for feature in feature_names:
        print("-", feature)
else:
    print("Model tidak menyimpan feature_names_in_.")

print("\n===== 4. TRANSFORMED FEATURE SCHEMA =====")

for step_name, step_object in model.named_steps.items():
    if hasattr(step_object, "get_feature_names_out"):
        try:
            names = step_object.get_feature_names_out()
            print(f"\nFeatures from {step_name}:")
            for name in names:
                print("-", name)
        except Exception as exc:
            print(f"Tidak dapat mengambil feature names: {exc}")

print("\n===== 5. NUMERIC AND CATEGORICAL INPUTS =====")

for step_name, step_object in model.named_steps.items():
    if hasattr(step_object, "transformers_"):
        for name, transformer, columns in step_object.transformers_:
            print(f"\nTransformer: {name}")
            print("Columns:", list(columns))

print("\n===== 6. FINAL CHECK =====")

print("Model type:", type(model).__name__)
print("Experiment:", config.get("experiment"))
print("Alpha:", config.get("alpha"))
print("Training rows:", config.get("training_rows_eligible"))
print("Test rows:", config.get("test_rows"))
print("\nAudit selesai. Tidak ada training atau perubahan model.")
