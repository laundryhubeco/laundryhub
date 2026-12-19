from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"
OUT_DIR = ROOT / "experiments" / "duration_regression" / "audit"

OUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUSIONS = {
    "ORD04601": "Timestamp penyelesaian tidak dapat dipercaya: status impor sudah ironing sejak waktu penerimaan.",
    "ORD04602": "Timestamp penyelesaian tidak dapat dipercaya: status impor sudah washing sejak waktu penerimaan dan proses berikutnya baru tercatat pada 8 Desember."
}

orders = pd.read_csv(DATA_DIR / "orders_supabase.csv")

orders["received_at"] = pd.to_datetime(
    orders["received_at"], format="mixed", errors="coerce", utc=True
)
orders["completed_at"] = pd.to_datetime(
    orders["completed_at"], format="mixed", errors="coerce", utc=True
)

historical = orders[
    (orders["data_source"] == "historical")
    & orders["received_at"].notna()
    & orders["completed_at"].notna()
].copy()

historical["duration_hours"] = (
    historical["completed_at"] - historical["received_at"]
).dt.total_seconds() / 3600

historical["exclusion_reason"] = historical["order_code"].map(EXCLUSIONS)
historical["exclude_from_duration_model"] = (
    historical["exclusion_reason"].notna()
)

excluded = historical[
    historical["exclude_from_duration_model"]
].copy()

included = historical[
    ~historical["exclude_from_duration_model"]
].copy()

# Catat alasan eksklusi secara terpisah
exclusion_audit = excluded[
    [
        "order_code",
        "received_at",
        "completed_at",
        "duration_hours",
        "estimated_completed_at",
        "created_at",
        "updated_at",
        "exclusion_reason"
    ]
].copy()

exclusion_audit.to_csv(
    OUT_DIR / "duration_exclusion_audit.csv", index=False
)

# Ringkasan sebelum dan sesudah eksklusi
summary = []

for name, data in [
    ("before_exclusion", historical),
    ("after_exclusion", included)
]:
    summary.append({
        "dataset": name,
        "total_rows": len(data),
        "mean_duration": data["duration_hours"].mean(),
        "median_duration": data["duration_hours"].median(),
        "p90_duration": data["duration_hours"].quantile(0.90),
        "p95_duration": data["duration_hours"].quantile(0.95),
        "max_duration": data["duration_hours"].max()
    })

pd.DataFrame(summary).to_csv(
    OUT_DIR / "duration_exclusion_comparison.csv", index=False
)

# Dataset kandidat: hanya baris dengan timestamp target yang valid.
# Belum digunakan untuk training.
included.sort_values("received_at").to_csv(
    OUT_DIR / "duration_dataset_candidate.csv", index=False
)

print("===== AUDIT EKSKLUSI DURASI =====")
print("Historical valid sebelum eksklusi:", len(historical))
print("Jumlah eksklusi:", len(excluded))
print("Historical setelah eksklusi:", len(included))

print("\n===== DAFTAR EKSKLUSI =====")
print(
    exclusion_audit[
        ["order_code", "duration_hours", "exclusion_reason"]
    ].to_string(index=False)
)

print("\n===== PERBANDINGAN DISTRIBUSI =====")
print(pd.DataFrame(summary).round(3).to_string(index=False))

print("\n===== VALIDASI =====")
assert len(excluded) == 2
assert len(included) == len(historical) - 2
assert not included["order_code"].isin(EXCLUSIONS).any()

print("Validasi eksklusi berhasil.")
print("Dataset sumber tidak diubah.")
print("Belum ada model yang dilatih.")
print("\nOutput:", OUT_DIR)
