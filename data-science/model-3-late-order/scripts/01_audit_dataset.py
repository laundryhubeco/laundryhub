from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data-science" / "dataset"
MODEL_DIR = Path(__file__).resolve().parents[1]

orders_path = DATA_DIR / "orders_supabase.csv"
items_path = DATA_DIR / "order_items_supabase.csv"
services_path = DATA_DIR / "services.csv"

orders = pd.read_csv(orders_path)
items = pd.read_csv(items_path)
services = pd.read_csv(services_path)

# Parsing timestamp dengan format mixed
for col in ["received_at", "estimated_completed_at", "completed_at"]:
    if col in orders.columns:
        orders[col] = pd.to_datetime(
            orders[col], format="mixed", errors="coerce", utc=True
        )

# Audit ringkasan
summary = pd.DataFrame([
    {"item": "Jumlah seluruh order", "value": len(orders)},
    {"item": "Jumlah order item", "value": len(items)},
    {"item": "Jumlah layanan katalog", "value": len(services)},
    {
        "item": "Order tanpa completed_at",
        "value": orders["completed_at"].isna().sum()
    },
    {
        "item": "Order dengan estimated_completed_at",
        "value": orders["estimated_completed_at"].notna().sum()
    },
    {
        "item": "Order dengan received_at",
        "value": orders["received_at"].notna().sum()
    },
])

print("\n===== AUDIT DATASET MODEL 3 =====")
print(summary.to_string(index=False))

print("\n===== DISTRIBUSI STATUS ORDER =====")
print(orders["status"].value_counts(dropna=False).to_string())

print("\n===== RENTANG WAKTU ORDER =====")
print("Awal:", orders["received_at"].min())
print("Akhir:", orders["received_at"].max())

print("\n===== DUPLIKASI ID ORDER =====")
print("Orders:", orders["id"].duplicated().sum())
print("Order items:", items["id"].duplicated().sum()
      if "id" in items.columns else "Kolom id tidak tersedia")

# Simpan hasil audit hanya di direktori Model 3
output_dir = MODEL_DIR / "results" / "reports"
output_dir.mkdir(parents=True, exist_ok=True)

summary.to_csv(output_dir / "01_dataset_audit_summary.csv", index=False)

print("\nAudit selesai.")
print("Hasil tersimpan di:", output_dir / "01_dataset_audit_summary.csv")
