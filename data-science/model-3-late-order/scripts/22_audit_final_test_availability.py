
from pathlib import Path
import pandas as pd

# =========================================================
# 1. PATH
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"

OUT_DIR = (
    ROOT
    / "experiments"
    / "duration_regression"
    / "final_test_22"
)

AUDIT_DIR = OUT_DIR / "audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDED_CODES = ["ORD04601", "ORD04602"]

# =========================================================
# 2. LOAD DATA
# =========================================================

orders = pd.read_csv(DATA_DIR / "orders_supabase.csv")

for col in ["received_at", "completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col],
        format="mixed",
        errors="coerce",
        utc=True,
    )

historical = orders[
    (orders["data_source"] == "historical")
    & orders["received_at"].notna()
    & orders["completed_at"].notna()
].copy()

historical["duration_hours"] = (
    historical["completed_at"] - historical["received_at"]
).dt.total_seconds() / 3600

historical = historical[
    historical["duration_hours"] > 0
].copy()

historical = historical.sort_values(
    "received_at"
).reset_index(drop=True)

# =========================================================
# 3. RECREATE ORIGINAL TEMPORAL SPLIT
# =========================================================

n = len(historical)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

original_train = historical.iloc[:train_end].copy()
original_val = historical.iloc[train_end:val_end].copy()
original_test = historical.iloc[val_end:].copy()

train_cutoff = original_train["received_at"].max()
test_cutoff = original_val["received_at"].max()

# =========================================================
# 4. EXCLUDE TWO VERIFIED ANOMALIES
# =========================================================

historical_model = historical[
    ~historical["order_code"].isin(EXCLUDED_CODES)
].copy()

# Data yang masuk periode sebelum test
train_initial = historical_model[
    historical_model["received_at"] <= test_cutoff
].copy()

# Label harus sudah tersedia pada saat test dimulai
train_eligible = train_initial[
    train_initial["completed_at"] <= test_cutoff
].copy()

# Data test tetap utuh setelah pengecualian dua anomali
test = historical_model[
    historical_model["received_at"] > test_cutoff
].copy()

# =========================================================
# 5. AUDIT KETERSEDIAAN LABEL
# =========================================================

train_unavailable = train_initial[
    train_initial["completed_at"] > test_cutoff
].copy()

print("===== FINAL TEST AVAILABILITY AUDIT =====")
print("Original historical:", n)
print("Original training:", len(original_train))
print("Original validation:", len(original_val))
print("Original test:", len(original_test))

print("\n===== CUTOFF =====")
print("Initial training cutoff:", train_cutoff)
print("Final training cutoff:", test_cutoff)
print("Final training cutoff WIB:",
      test_cutoff.tz_convert("Asia/Jakarta"))

print("\n===== MODELING DATA =====")
print("Excluded anomaly codes:", EXCLUDED_CODES)
print("Training initial:", len(train_initial))
print("Training eligible:", len(train_eligible))
print("Training labels unavailable:", len(train_unavailable))
print("Final test:", len(test))

print("\n===== LABEL AVAILABILITY =====")
print("Eligible label available:",
      int((train_initial["completed_at"] <= test_cutoff).sum()))
print("Unavailable label:",
      int((train_initial["completed_at"] > test_cutoff).sum()))

# =========================================================
# 6. ASSERTIONS
# =========================================================

assert n == 4570
assert len(original_train) == 3199
assert len(original_val) == 685
assert len(original_test) == 686

assert len(train_initial) == 3884
assert len(test) == 684

assert (
    train_eligible["completed_at"] <= test_cutoff
).all()

assert (
    train_eligible["received_at"] <= test_cutoff
).all()

assert (
    test["received_at"] > test_cutoff
).all()

assert not train_eligible["order_code"].isin(
    EXCLUDED_CODES
).any()

assert not test["order_code"].isin(
    EXCLUDED_CODES
).any()

# =========================================================
# 7. SAVE AUDIT FILES
# =========================================================

summary = pd.DataFrame([
    {
        "dataset": "original_training",
        "rows": len(original_train),
    },
    {
        "dataset": "original_validation",
        "rows": len(original_val),
    },
    {
        "dataset": "original_test",
        "rows": len(original_test),
    },
    {
        "dataset": "final_training_initial",
        "rows": len(train_initial),
    },
    {
        "dataset": "final_training_eligible",
        "rows": len(train_eligible),
    },
    {
        "dataset": "training_labels_unavailable",
        "rows": len(train_unavailable),
    },
    {
        "dataset": "final_test_after_exclusion",
        "rows": len(test),
    },
])

summary.to_csv(
    AUDIT_DIR / "final_test_availability_summary.csv",
    index=False,
)

train_unavailable[
    [
        "order_code",
        "received_at",
        "completed_at",
        "duration_hours",
    ]
].to_csv(
    AUDIT_DIR / "training_labels_unavailable.csv",
    index=False,
)

test[
    [
        "order_code",
        "received_at",
        "completed_at",
        "duration_hours",
    ]
].to_csv(
    AUDIT_DIR / "final_test_manifest.csv",
    index=False,
)

print("\n===== SUMMARY =====")
print(summary.to_string(index=False))

print("\nAudit berhasil.")
print("Output:", AUDIT_DIR)
print("Test belum digunakan untuk evaluasi.")
print("Dataset sumber tidak diubah.")
