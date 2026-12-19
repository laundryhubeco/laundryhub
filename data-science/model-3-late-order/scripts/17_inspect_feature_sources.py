import pandas as pd
from pathlib import Path

root = Path("data-science")
model_dir = root / "model-3-late-order"

files = {
    "ORDERS": root / "dataset/orders_supabase.csv",
    "ORDER ITEMS": root / "dataset/order_items_supabase.csv",
    "SERVICES": root / "dataset/services.csv",
}

for name, path in files.items():
    print(f"\n{'='*65}")
    print(name)
    print("="*65)

    if not path.exists():
        print("FILE TIDAK DITEMUKAN:", path)
        continue

    df = pd.read_csv(path)
    print("Shape:", df.shape)
    print("Kolom:", df.columns.tolist())
    print("\nContoh data:")
    print(df.head(3).to_string(index=False))

print(f"\n{'='*65}")
print("FITUR PADA SCRIPT TRAINING MODEL")
print("="*65)

training_script = model_dir / "scripts/14_train_duration_baseline.py"

if training_script.exists():
    lines = training_script.read_text(encoding="utf-8").splitlines()

    keywords = [
        "quantity", "total_amount", "unit_price",
        "service_name", "merge(", "groupby(",
        "received_hour", "received_dayofweek",
        "feature_cols", "features"
    ]

    for i, line in enumerate(lines, start=1):
        if any(word in line.lower() for word in keywords):
            print(f"{i}: {line}")
else:
    print("Script training tidak ditemukan:", training_script)

print("\n===== PEMERIKSAAN SELESAI =====")
