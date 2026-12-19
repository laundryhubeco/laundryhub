
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data-science" / "dataset"

orders = pd.read_csv(DATA_DIR / "orders_supabase.csv")

for col in [
    "received_at",
    "estimated_completed_at",
    "completed_at",
]:
    orders[col] = pd.to_datetime(
        orders[col],
        format="mixed",
        errors="coerce",
        utc=True,
    )

# Dataset yang sama dengan eksperimen Model 3
df = orders[
    (orders["data_source"] == "historical")
    & orders["received_at"].notna()
    & orders["estimated_completed_at"].notna()
    & orders["completed_at"].notna()
].copy()

df = df.sort_values("received_at").reset_index(drop=True)

# Split sama dengan eksperimen sebelumnya
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train = df.iloc[:train_end].copy()
validation = df.iloc[train_end:val_end].copy()
test = df.iloc[val_end:].copy()

# Simulasi waktu model mulai dilatih:
# batas akhir tanggal penerimaan data training
training_cutoff = train["received_at"].max()

# Apakah label training sudah tersedia pada cutoff?
train["label_available"] = (
    train["completed_at"] <= training_cutoff
)

# Pemeriksaan tambahan
df["estimate_before_received"] = (
    df["estimated_completed_at"] < df["received_at"]
)

df["completion_before_received"] = (
    df["completed_at"] < df["received_at"]
)

print("\n===== DATASET =====")
print("Total:", len(df))
print("Train:", len(train))
print("Validation:", len(validation))
print("Test:", len(test))

print("\n===== TRAINING CUTOFF =====")
print("Cutoff:", training_cutoff)

print("\n===== KETERSEDIAAN LABEL TRAIN =====")
print("Total training:", len(train))
print(
    "Label sudah tersedia:",
    int(train["label_available"].sum())
)
print(
    "Label belum tersedia:",
    int((~train["label_available"]).sum())
)

print("\n===== ORDER TRAIN DENGAN LABEL BELUM TERSEDIA =====")
unavailable = train.loc[
    ~train["label_available"],
    [
        "order_code",
        "received_at",
        "estimated_completed_at",
        "completed_at",
    ],
]

print("Jumlah:", len(unavailable))
print(unavailable.head(30).to_string(index=False))

print("\n===== ANOMALI TIMESTAMP =====")
print(
    "Deadline sebelum diterima:",
    int(df["estimate_before_received"].sum())
)
print(
    "Selesai sebelum diterima:",
    int(df["completion_before_received"].sum())
)

print("\n===== DISTRIBUSI WAKTU SELESAI =====")

completed_dates = train["completed_at"].dropna()

print("Paling awal :", completed_dates.min())
print("Median      :", completed_dates.sort_values().iloc[len(completed_dates) // 2])
print("Paling akhir:", completed_dates.max())

print("\nAudit ketersediaan label selesai.")
print("Tidak ada dataset atau model yang diubah.")
