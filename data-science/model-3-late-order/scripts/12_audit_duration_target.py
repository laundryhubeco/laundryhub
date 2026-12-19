from pathlib import Path
import pandas as pd
import numpy as np

# ==================================================
# 1. PATH
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data-science" / "dataset"

OUT_DIR = ROOT / "experiments" / "duration_regression" / "audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. LOAD DATA
# ==================================================

orders = pd.read_csv(DATA_DIR / "orders_supabase.csv")
items = pd.read_csv(DATA_DIR / "order_items_supabase.csv")

for col in ["received_at", "completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col],
        format="mixed",
        errors="coerce",
        utc=True
    )

print("\n===== DATA AWAL =====")
print("Orders:", len(orders))
print("Items :", len(items))

# ==================================================
# 3. AUDIT TIMESTAMP
# ==================================================

historical = orders[
    orders["data_source"].eq("historical")
].copy()

historical["duration_hours"] = (
    historical["completed_at"] - historical["received_at"]
).dt.total_seconds() / 3600

timestamp_audit = pd.DataFrame([{
    "historical_orders": len(historical),
    "missing_received_at": historical["received_at"].isna().sum(),
    "missing_completed_at": historical["completed_at"].isna().sum(),
    "negative_duration": (
        historical["duration_hours"] < 0
    ).sum(),
    "zero_duration": (
        historical["duration_hours"] == 0
    ).sum(),
    "positive_duration": (
        historical["duration_hours"] > 0
    ).sum()
}])

print("\n===== TIMESTAMP AUDIT =====")
print(timestamp_audit.to_string(index=False))

# ==================================================
# 4. FILTER VALID DURATION
# ==================================================

df = historical[
    historical["received_at"].notna()
    & historical["completed_at"].notna()
    & (historical["duration_hours"] > 0)
].copy()

# ==================================================
# 5. AGGREGATE ITEM FEATURES
# ==================================================

item_features = items.groupby("order_id").agg(
    quantity=("quantity", "sum"),
    unit_price=("unit_price", "mean"),
    service_name=(
        "service_name_snapshot",
        lambda x: " + ".join(
            sorted(x.dropna().astype(str).unique())
        )
    ),
    item_line_count=("order_id", "size"),
    service_type_count=(
        "service_name_snapshot",
        "nunique"
    )
).reset_index()

df = df.merge(
    item_features,
    left_on="id",
    right_on="order_id",
    how="left",
    validate="one_to_one"
)

df["received_wib"] = (
    df["received_at"].dt.tz_convert("Asia/Jakarta")
)

df["received_hour"] = df["received_wib"].dt.hour
df["received_dayofweek"] = df["received_wib"].dt.dayofweek

df = df.sort_values("received_at").reset_index(drop=True)

# ==================================================
# 6. DATA QUALITY AUDIT
# ==================================================

quality = pd.DataFrame([{
    "valid_duration_rows": len(df),
    "missing_item_features": df["quantity"].isna().sum(),
    "missing_service_name": df["service_name"].isna().sum(),
    "single_item_orders": (
        df["item_line_count"] == 1
    ).sum(),
    "multiple_item_orders": (
        df["item_line_count"] > 1
    ).sum(),
    "multiple_service_orders": (
        df["service_type_count"] > 1
    ).sum()
}])

item_distribution = (
    df["item_line_count"]
    .value_counts(dropna=False)
    .sort_index()
    .rename_axis("item_line_count")
    .reset_index(name="order_count")
)

print("\n===== FEATURE QUALITY =====")
print(quality.to_string(index=False))

print("\n===== ITEM LINE DISTRIBUTION =====")
print(item_distribution.to_string(index=False))

# ==================================================
# 7. DURATION DISTRIBUTION
# ==================================================

def duration_summary(data, group_name):
    values = data["duration_hours"].dropna()

    if len(values) == 0:
        return {
            "group": group_name,
            "n": 0
        }

    return {
        "group": group_name,
        "n": len(values),
        "mean_hours": values.mean(),
        "std_hours": values.std(),
        "min_hours": values.min(),
        "p25_hours": values.quantile(0.25),
        "median_hours": values.median(),
        "p75_hours": values.quantile(0.75),
        "p90_hours": values.quantile(0.90),
        "p95_hours": values.quantile(0.95),
        "p99_hours": values.quantile(0.99),
        "max_hours": values.max()
    }

summary_rows = [
    duration_summary(df, "all_valid_historical")
]

# ==================================================
# 8. CHRONOLOGICAL SPLIT
# ==================================================

n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_raw = df.iloc[:train_end].copy()
val_df = df.iloc[train_end:val_end].copy()
test_df = df.iloc[val_end:].copy()

training_cutoff = train_raw["received_at"].max()

train_eligible = train_raw[
    train_raw["completed_at"] <= training_cutoff
].copy()

split_rows = []

for split_name, split_df in [
    ("training_initial", train_raw),
    ("training_eligible", train_eligible),
    ("validation", val_df),
    ("test_diagnostic", test_df)
]:
    if len(split_df) == 0:
        continue

    summary_rows.append(
        duration_summary(split_df, split_name)
    )

    split_rows.append({
        "split": split_name,
        "rows": len(split_df),
        "period_start": split_df["received_at"].min(),
        "period_end": split_df["received_at"].max(),
        "median_duration_hours": (
            split_df["duration_hours"].median()
        ),
        "mean_duration_hours": (
            split_df["duration_hours"].mean()
        )
    })

# ==================================================
# 9. SERVICE DURATION
# ==================================================

service_summary = (
    df.groupby("service_name", dropna=False)
    .agg(
        total_orders=("duration_hours", "size"),
        mean_duration_hours=("duration_hours", "mean"),
        median_duration_hours=("duration_hours", "median"),
        p90_duration_hours=(
            "duration_hours",
            lambda x: x.quantile(0.90)
        ),
        p95_duration_hours=(
            "duration_hours",
            lambda x: x.quantile(0.95)
        )
    )
    .reset_index()
    .sort_values("total_orders", ascending=False)
)

# ==================================================
# 10. OUTLIER REVIEW
# ==================================================

q1 = df["duration_hours"].quantile(0.25)
q3 = df["duration_hours"].quantile(0.75)
iqr = q3 - q1

lower_bound = max(0, q1 - 1.5 * iqr)
upper_bound = q3 + 1.5 * iqr

outliers = df[
    (df["duration_hours"] < lower_bound)
    | (df["duration_hours"] > upper_bound)
].copy()

outlier_review = outliers[
    [
        "order_code",
        "received_at",
        "completed_at",
        "duration_hours",
        "service_name",
        "quantity",
        "total_amount"
    ]
].sort_values("duration_hours", ascending=False)

print("\n===== DURATION DISTRIBUTION =====")
print(pd.DataFrame(summary_rows).round(3).to_string(index=False))

print("\n===== OUTLIER REVIEW =====")
print("Q1:", round(q1, 3))
print("Q3:", round(q3, 3))
print("IQR:", round(iqr, 3))
print("Lower bound:", round(lower_bound, 3))
print("Upper bound:", round(upper_bound, 3))
print("Outlier count:", len(outliers))

print("\n===== TRAINING AVAILABILITY =====")
print("Initial training:", len(train_raw))
print("Eligible training:", len(train_eligible))
print("Excluded:", len(train_raw) - len(train_eligible))
print("Training cutoff:", training_cutoff)
print("Validation:", len(val_df))
print("Test diagnostic:", len(test_df))

# ==================================================
# 11. SAVE AUDIT RESULTS
# ==================================================

timestamp_audit.to_csv(
    OUT_DIR / "timestamp_audit.csv",
    index=False
)

quality.to_csv(
    OUT_DIR / "feature_quality.csv",
    index=False
)

item_distribution.to_csv(
    OUT_DIR / "item_line_distribution.csv",
    index=False
)

pd.DataFrame(summary_rows).to_csv(
    OUT_DIR / "duration_distribution.csv",
    index=False
)

pd.DataFrame(split_rows).to_csv(
    OUT_DIR / "duration_split_summary.csv",
    index=False
)

service_summary.to_csv(
    OUT_DIR / "service_duration_summary.csv",
    index=False
)

outlier_review.to_csv(
    OUT_DIR / "duration_outlier_review.csv",
    index=False
)

print("\n===== AUDIT SELESAI =====")
print("Output:", OUT_DIR)
print("Tidak ada model yang dilatih.")
print("Tidak ada dataset sumber yang diubah.")
