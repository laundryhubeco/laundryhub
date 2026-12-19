from pathlib import Path
import numpy as np
import pandas as pd

# ==================================================
# 1. PATH
# ==================================================

ROOT = Path("data-science/model-3-late-order")
DATA = Path("data-science/dataset")
REPORT_DIR = ROOT / "results/reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. LOAD DATA
# ==================================================

orders = pd.read_csv(DATA / "orders_supabase.csv")
items = pd.read_csv(DATA / "order_items_supabase.csv")

for col in ["received_at", "estimated_completed_at", "completed_at"]:
    orders[col] = pd.to_datetime(
        orders[col],
        format="mixed",
        errors="coerce",
        utc=True
    )

df = orders[
    (orders["data_source"] == "historical")
    & orders["completed_at"].notna()
    & orders["estimated_completed_at"].notna()
].copy()

# Label sementara, sama dengan eksperimen sebelumnya
df["late"] = (
    df["completed_at"] > df["estimated_completed_at"]
).astype(int)

# ==================================================
# 3. FEATURE ENGINEERING
# ==================================================

item_features = items.groupby("order_id").agg(
    quantity=("quantity", "sum"),
    unit_price=("unit_price", "mean"),
    service_name=("service_name_snapshot", "first")
).reset_index()

df = df.merge(
    item_features,
    left_on="id",
    right_on="order_id",
    how="left",
    validate="one_to_one"
)

received_wib = df["received_at"].dt.tz_convert("Asia/Jakarta")

df["received_hour"] = received_wib.dt.hour
df["received_dayofweek"] = received_wib.dt.day_of_week
df["month"] = received_wib.dt.strftime("%Y-%m")

FEATURES = [
    "received_hour",
    "received_dayofweek",
    "quantity",
    "unit_price",
    "total_amount",
    "service_name"
]

df = df.sort_values("received_at").reset_index(drop=True)

# ==================================================
# 4. CHRONOLOGICAL SPLIT
# ==================================================

n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

df["split"] = "test"
df.loc[:train_end - 1, "split"] = "train"
df.loc[train_end:val_end - 1, "split"] = "validation"

print("===== SPLIT CHECK =====")
print(df["split"].value_counts())

# ==================================================
# 5. SUMMARY PER SPLIT
# ==================================================

split_summary = (
    df.groupby("split")
    .agg(
        total_orders=("late", "size"),
        late_orders=("late", "sum"),
        late_rate=("late", "mean"),
        start_date=("received_at", "min"),
        end_date=("received_at", "max")
    )
    .reindex(["train", "validation", "test"])
    .reset_index()
)

split_summary.to_csv(
    REPORT_DIR / "07_split_summary.csv",
    index=False
)

# ==================================================
# 6. MONTHLY LATE RATE
# ==================================================

monthly = (
    df.groupby(["split", "month"])
    .agg(
        total_orders=("late", "size"),
        late_orders=("late", "sum"),
        late_rate=("late", "mean")
    )
    .reset_index()
    .sort_values(["split", "month"])
)

monthly.to_csv(
    REPORT_DIR / "07_monthly_late_rate.csv",
    index=False
)

# ==================================================
# 7. LATE RATE BY SERVICE AND SPLIT
# ==================================================

service_summary = (
    df.groupby(["split", "service_name"], dropna=False)
    .agg(
        total_orders=("late", "size"),
        late_orders=("late", "sum"),
        late_rate=("late", "mean")
    )
    .reset_index()
    .sort_values(["service_name", "split"])
)

service_summary.to_csv(
    REPORT_DIR / "07_service_late_rate.csv",
    index=False
)

# ==================================================
# 8. NUMERIC FEATURE DRIFT
# ==================================================

numeric_features = [
    "received_hour",
    "received_dayofweek",
    "quantity",
    "unit_price",
    "total_amount"
]

train = df[df["split"] == "train"]
validation = df[df["split"] == "validation"]
test = df[df["split"] == "test"]

def calculate_psi(reference, comparison, bins=10):
    reference = pd.to_numeric(
        reference, errors="coerce"
    ).dropna()

    comparison = pd.to_numeric(
        comparison, errors="coerce"
    ).dropna()

    if reference.empty or comparison.empty:
        return np.nan

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(reference.quantile(quantiles).values)

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_bins = pd.cut(
        reference, bins=edges, include_lowest=True
    )

    comp_bins = pd.cut(
        comparison, bins=edges, include_lowest=True
    )

    ref_dist = ref_bins.value_counts(
        normalize=True, sort=False
    )

    comp_dist = comp_bins.value_counts(
        normalize=True, sort=False
    )

    ref_dist = ref_dist.clip(lower=0.0001)
    comp_dist = comp_dist.clip(lower=0.0001)

    return float(
        ((comp_dist - ref_dist) *
         np.log(comp_dist / ref_dist)).sum()
    )

numeric_results = []

for feature in numeric_features:

    train_values = train[feature]
    val_values = validation[feature]
    test_values = test[feature]

    train_std = train_values.std()

    if pd.isna(train_std) or train_std == 0:
        smd_val = np.nan
        smd_test = np.nan
    else:
        smd_val = (
            val_values.mean() - train_values.mean()
        ) / train_std

        smd_test = (
            test_values.mean() - train_values.mean()
        ) / train_std

    numeric_results.append({
        "feature": feature,
        "train_mean": train_values.mean(),
        "validation_mean": val_values.mean(),
        "test_mean": test_values.mean(),
        "train_std": train_std,
        "validation_smd": smd_val,
        "test_smd": smd_test,
        "validation_psi": calculate_psi(
            train_values, val_values
        ),
        "test_psi": calculate_psi(
            train_values, test_values
        )
    })

numeric_drift = pd.DataFrame(numeric_results)

numeric_drift.to_csv(
    REPORT_DIR / "07_numeric_feature_drift.csv",
    index=False
)

# ==================================================
# 9. CATEGORICAL FEATURE DRIFT
# ==================================================

def categorical_psi(reference, comparison):
    ref = reference.fillna("MISSING").astype(str)
    comp = comparison.fillna("MISSING").astype(str)

    categories = sorted(set(ref) | set(comp))

    ref_dist = ref.value_counts(normalize=True)
    comp_dist = comp.value_counts(normalize=True)

    psi = 0.0

    for category in categories:
        p = max(ref_dist.get(category, 0), 0.0001)
        q = max(comp_dist.get(category, 0), 0.0001)
        psi += (q - p) * np.log(q / p)

    return float(psi)

train_services = set(train["service_name"].dropna().astype(str))
val_services = set(validation["service_name"].dropna().astype(str))
test_services = set(test["service_name"].dropna().astype(str))

categorical_results = []

for split_name, split_df, service_set in [
    ("validation", validation, val_services),
    ("test", test, test_services)
]:
    categorical_results.append({
        "feature": "service_name",
        "comparison": split_name,
        "psi": categorical_psi(
            train["service_name"],
            split_df["service_name"]
        ),
        "unseen_categories": "; ".join(
            sorted(service_set - train_services)
        ),
        "unseen_category_count": len(
            service_set - train_services
        )
    })

categorical_drift = pd.DataFrame(categorical_results)

categorical_drift.to_csv(
    REPORT_DIR / "07_categorical_feature_drift.csv",
    index=False
)

# ==================================================
# 10. DISPLAY RESULTS
# ==================================================

print("\n===== SPLIT SUMMARY =====")
print(split_summary.to_string(index=False))

print("\n===== MONTHLY LATE RATE =====")
print(monthly.to_string(index=False))

print("\n===== SERVICE LATE RATE =====")
print(service_summary.to_string(index=False))

print("\n===== NUMERIC FEATURE DRIFT =====")
print(numeric_drift.round(4).to_string(index=False))

print("\n===== CATEGORICAL FEATURE DRIFT =====")
print(categorical_drift.to_string(index=False))

print("\n===== OUTPUT FILES =====")
for filename in [
    "07_split_summary.csv",
    "07_monthly_late_rate.csv",
    "07_service_late_rate.csv",
    "07_numeric_feature_drift.csv",
    "07_categorical_feature_drift.csv"
]:
    print(REPORT_DIR / filename)

print("\nAudit diagnostik selesai.")
print("Tidak ada model yang dilatih atau diubah.")
print("Tidak ada dataset sumber yang dimodifikasi.")
