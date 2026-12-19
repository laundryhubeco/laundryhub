import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path("data-science")
BASE = ROOT / "model-3-late-order/experiments/duration_regression"

pred_path = BASE / "reports/ridge_validation_predictions.csv"
orders_path = BASE / "audit/duration_dataset_candidate.csv"
items_path = ROOT / "dataset/order_items_supabase.csv"

out_dir = BASE / "metrics"
out_dir.mkdir(parents=True, exist_ok=True)

pred = pd.read_csv(pred_path)
orders = pd.read_csv(orders_path)
items = pd.read_csv(items_path)

# Normalisasi tipe data
pred["received_at"] = pd.to_datetime(
    pred["received_at"], errors="coerce", utc=True
)

for col in ["quantity", "unit_price", "line_total"]:
    items[col] = pd.to_numeric(items[col], errors="coerce")

orders["total_amount"] = pd.to_numeric(
    orders["total_amount"], errors="coerce"
)

# Agregasi item per pesanan
item_features = (
    items.groupby("order_id")
    .agg(
        quantity=("quantity", "sum"),
        unit_price=("unit_price", "mean"),
        item_lines=("id", "count"),
        service_count=("service_id", "nunique"),
        item_service_name=("service_name_snapshot",
                      lambda x: " | ".join(sorted(x.dropna().astype(str).unique()))),
        item_total=("line_total", "sum"),
    )
    .reset_index()
)

# Hubungkan prediksi, pesanan, dan item
data = pred.merge(
    orders[["id", "order_code", "total_amount"]],
    on="order_code",
    how="left",
    validate="one_to_one"
)

data = data.merge(
    item_features,
    left_on="id",
    right_on="order_id",
    how="left",
    validate="one_to_one"
)

data["error"] = (
    data["predicted_duration_hours"] -
    data["actual_duration_hours"]
)
data["absolute_error"] = data["error"].abs()

print("\n===== VALIDASI JOIN =====")
print("Jumlah prediksi:", len(pred))
print("Order tidak ditemukan:", data["id"].isna().sum())
print("Item tidak ditemukan:", data["quantity"].isna().sum())
print("Jumlah item lines:")
print(data["item_lines"].value_counts(dropna=False).sort_index())
print("Jumlah jenis layanan:")
print(data["service_count"].value_counts(dropna=False).sort_index())

# Ringkasan fitur numerik
numeric = [
    "actual_duration_hours",
    "predicted_duration_hours",
    "error",
    "absolute_error",
    "quantity",
    "unit_price",
    "total_amount",
    "item_lines",
    "service_count",
]

print("\n===== KORELASI FITUR DENGAN ERROR =====")
corr = data[numeric].corr(method="spearman")
print(
    corr[["absolute_error", "error"]]
    .sort_values("absolute_error", ascending=False)
    .round(3)
    .to_string()
)

corr.to_csv(out_dir / "feature_error_spearman.csv")

# Error menurut jumlah kuantitas
data["quantity_group"] = pd.cut(
    data["quantity"],
    bins=[-np.inf, 1, 3, 5, 10, np.inf],
    labels=["<=1", ">1-3", ">3-5", ">5-10", ">10"]
)

quantity_summary = (
    data.groupby("quantity_group", observed=False)
    .agg(
        orders=("order_code", "count"),
        quantity_mean=("quantity", "mean"),
        actual_mean=("actual_duration_hours", "mean"),
        MAE=("absolute_error", "mean"),
        mean_error=("error", "mean"),
    )
    .reset_index()
)

print("\n===== ERROR BERDASARKAN KUANTITAS =====")
print(quantity_summary.round(3).to_string(index=False))
quantity_summary.to_csv(
    out_dir / "error_by_quantity.csv", index=False
)

# Error menurut nilai transaksi
data["amount_group"] = pd.qcut(
    data["total_amount"],
    q=4,
    duplicates="drop"
)

amount_summary = (
    data.groupby("amount_group", observed=False)
    .agg(
        orders=("order_code", "count"),
        amount_mean=("total_amount", "mean"),
        actual_mean=("actual_duration_hours", "mean"),
        MAE=("absolute_error", "mean"),
        mean_error=("error", "mean"),
    )
    .reset_index()
)

print("\n===== ERROR BERDASARKAN NILAI TRANSAKSI =====")
print(amount_summary.round(3).to_string(index=False))
amount_summary.to_csv(
    out_dir / "error_by_amount.csv", index=False
)

# Error menurut kompleksitas item
complexity_summary = (
    data.groupby(["item_lines", "service_count"], dropna=False)
    .agg(
        orders=("order_code", "count"),
        actual_mean=("actual_duration_hours", "mean"),
        MAE=("absolute_error", "mean"),
        mean_error=("error", "mean"),
    )
    .reset_index()
)

print("\n===== ERROR BERDASARKAN KOMPLEKSITAS ITEM =====")
print(complexity_summary.round(3).to_string(index=False))
complexity_summary.to_csv(
    out_dir / "error_by_item_complexity.csv", index=False
)

# Periksa khusus pesanan berdurasi panjang
long_orders = data[data["actual_duration_hours"] >= 60].copy()

print("\n===== PESANAN DENGAN DURASI AKTUAL >= 60 JAM =====")
cols = [
    "order_code", "item_service_name", "quantity", "unit_price",
    "total_amount", "item_lines", "service_count",
    "actual_duration_hours", "predicted_duration_hours",
    "error", "absolute_error"
]

print(
    long_orders[cols]
    .sort_values("actual_duration_hours", ascending=False)
    .to_string(index=False)
)

long_orders[cols].to_csv(
    out_dir / "long_duration_feature_review.csv",
    index=False
)

# Simpan dataset audit lengkap
data.to_csv(
    out_dir / "validation_feature_error_audit.csv",
    index=False
)

print("\n===== AUDIT FITUR SELESAI =====")
print("Output:", out_dir.resolve())

