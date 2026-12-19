import pandas as pd
from pathlib import Path

base = Path("data-science/model-3-late-order/experiments/duration_regression")

files = [
    base / "reports/ridge_validation_predictions.csv",
    base / "audit/duration_dataset_candidate.csv",
]

for path in files:
    print(f"\n===== {path.name} =====")
    if not path.exists():
        print("FILE TIDAK DITEMUKAN:", path)
        continue

    df = pd.read_csv(path)
    print("Shape:", df.shape)
    print("Kolom:")
    print(df.columns.tolist())
    print("\nContoh data:")
    print(df.head(3).to_string(index=False))
