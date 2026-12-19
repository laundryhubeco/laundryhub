from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    brier_score_loss,
)

# ------------------------------------------------------------------
# KONFIGURASI
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    ROOT
    / "experiments"
    / "model3_algorithm_comparison"
    / "top5_algo_oof_predictions.csv"
)
OUT_DIR = ROOT / "experiments" / "model3_threshold_optimization"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = np.round(np.arange(0.20, 0.56, 0.01), 2)

print("=" * 72)
print("MODEL 3 - EXPERIMENT D+E: THRESHOLD, CALIBRATION & STABILITY ANALYSIS")
print("=" * 72)

df = pd.read_csv(INPUT_PATH)
df["config"] = df["feature_set"] + "|" + df["model"]

# Kandidat yang dibandingkan
PRIMARY = "eta_smooth_huber|logreg_c100_none"
BALANCED_SIBLING = "eta_smooth_huber|logreg_c1_bal"
SVM_CHALLENGER = "compact_with_history|svm_rbf_c03_none"
ANCHOR = "history_plus_duration|logreg_c100_none"

# ------------------------------------------------------------------
# 1. RINGKASAN KUALITAS PROBABILITAS & UJI BLEND 50/50
# ------------------------------------------------------------------
primary_df = df[df["config"] == PRIMARY].copy()
svm_df = df[df["config"] == SVM_CHALLENGER].copy()

blend_df = primary_df[["month", "order_id", "actual_late", "probability"]].merge(
    svm_df[["month", "order_id", "probability"]],
    on=["month", "order_id"],
    suffixes=("_lr", "_svm"),
    validate="one_to_one",
)
blend_df["probability"] = 0.5 * blend_df["probability_lr"] + 0.5 * blend_df["probability_svm"]
blend_df["config"] = "blend_50_50|lr_huber+svm_compact"

eval_all = pd.concat(
    [
        df[df["config"].isin([PRIMARY, BALANCED_SIBLING, SVM_CHALLENGER, ANCHOR])][
            ["month", "order_id", "actual_late", "probability", "config"]
        ],
        blend_df[["month", "order_id", "actual_late", "probability", "config"]],
    ],
    ignore_index=True,
)

prob_rows = []
for cfg, group in eval_all.groupby("config"):
    monthly_pr = []
    monthly_roc = []
    for _, mg in group.groupby("month"):
        monthly_pr.append(average_precision_score(mg["actual_late"], mg["probability"]))
        monthly_roc.append(roc_auc_score(mg["actual_late"], mg["probability"]))

    prob_rows.append({
        "config": cfg,
        "mean_pr_auc": np.mean(monthly_pr),
        "std_pr_auc": np.std(monthly_pr, ddof=1),
        "mean_roc_auc": np.mean(monthly_roc),
        "pooled_pr_auc": average_precision_score(group["actual_late"], group["probability"]),
        "brier_score": brier_score_loss(group["actual_late"], group["probability"]),
        "actual_late_rate": group["actual_late"].mean(),
        "mean_pred_prob": group["probability"].mean(),
        "prob_p10": group["probability"].quantile(0.10),
        "prob_p50": group["probability"].quantile(0.50),
        "prob_p90": group["probability"].quantile(0.90),
    })

prob_summary = (
    pd.DataFrame(prob_rows)
    .sort_values("mean_pr_auc", ascending=False)
    .reset_index(drop=True)
)
prob_summary.to_csv(OUT_DIR / "probability_and_blend_summary.csv", index=False)

print("\n1. KUALITAS PROBABILITAS, KALIBRASI & BLEND (OOF VALIDATION)")
print(prob_summary.round(4).to_string(index=False))

# ------------------------------------------------------------------
# 2. THRESHOLD SWEEP PADA MODEL UTAMA (PRIMARY)
# ------------------------------------------------------------------
def evaluate_threshold(data_part: pd.DataFrame, threshold: float) -> dict:
    y_true = data_part["actual_late"].to_numpy()
    probs = data_part["probability"].to_numpy()
    y_pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "alert_rate": float(y_pred.mean()),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }

sweep_rows = [evaluate_threshold(primary_df, t) for t in THRESHOLDS]
sweep_df = pd.DataFrame(sweep_rows)
sweep_df.to_csv(OUT_DIR / "primary_threshold_sweep.csv", index=False)

best_f1_row = sweep_df.loc[sweep_df["f1"].idxmax()]
best_bal_row = sweep_df.loc[sweep_df["balanced_accuracy"].idxmax()]
high_rec_candidates = sweep_df[sweep_df["recall"] >= 0.60]
best_rec60_row = (
    high_rec_candidates.loc[high_rec_candidates["precision"].idxmax()]
    if not high_rec_candidates.empty
    else best_f1_row
)

print(f"\n2. THRESHOLD SWEEP - {PRIMARY} (N={len(primary_df)}, late_rate={primary_df['actual_late'].mean():.4f})")
display_thresholds = [0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.50]
print(sweep_df[sweep_df["threshold"].isin(display_thresholds)].round(4).to_string(index=False))

print("\nRINGKASAN KANDIDAT THRESHOLD:")
candidates = pd.DataFrame([
    {"strategy": "max_f1", **best_f1_row.to_dict()},
    {"strategy": "max_balanced_accuracy", **best_bal_row.to_dict()},
    {"strategy": "recall_at_least_60pct", **best_rec60_row.to_dict()},
])
candidates.to_csv(OUT_DIR / "threshold_candidates.csv", index=False)
print(candidates.round(4).to_string(index=False))

# ------------------------------------------------------------------
# 3. UJI STABILITAS THRESHOLD (LEAVE-ONE-MONTH-OUT)
# ------------------------------------------------------------------
lomo_rows = []
months = sorted(primary_df["month"].unique())
for hold_month in months:
    train_part = primary_df[primary_df["month"] != hold_month]
    test_part = primary_df[primary_df["month"] == hold_month]

    t_grid = [evaluate_threshold(train_part, t) for t in THRESHOLDS]
    t_df = pd.DataFrame(t_grid)
    chosen_t = float(t_df.loc[t_df["balanced_accuracy"].idxmax(), "threshold"])

    res = evaluate_threshold(test_part, chosen_t)
    res["month"] = hold_month
    res["late_rate"] = test_part["actual_late"].mean()
    res["pr_auc"] = average_precision_score(test_part["actual_late"], test_part["probability"])
    res["roc_auc"] = roc_auc_score(test_part["actual_late"], test_part["probability"])
    lomo_rows.append(res)

lomo_df = pd.DataFrame(lomo_rows)[[
    "month", "threshold", "late_rate", "alert_rate",
    "pr_auc", "roc_auc", "precision", "recall", "f1",
    "balanced_accuracy", "tp", "fp", "fn", "tn",
]]
lomo_df.to_csv(OUT_DIR / "lomo_threshold_stability.csv", index=False)

print("\n3. STABILITAS THRESHOLD PER BULAN (LEAVE-ONE-MONTH-OUT, MAX BALANCED ACC)")
print(lomo_df.round(4).to_string(index=False))
print(
    f"Rata-rata LOMO -> Threshold={lomo_df['threshold'].mean():.3f} | "
    f"P={lomo_df['precision'].mean():.4f} | "
    f"R={lomo_df['recall'].mean():.4f} | "
    f"F1={lomo_df['f1'].mean():.4f} | "
    f"BalAcc={lomo_df['balanced_accuracy'].mean():.4f}"
)

# ------------------------------------------------------------------
# 4. EVALUASI TOP-K RISK ALERT (KEBUTUHAN OPERASIONAL LAUNDRYHUB)
# ------------------------------------------------------------------
base_late_rate = primary_df["actual_late"].mean()
topk_rows = []
for pct in [0.10, 0.20, 0.30, 0.40, 0.50]:
    cutoff = float(primary_df["probability"].quantile(1 - pct))
    res = evaluate_threshold(primary_df, cutoff)
    res["top_k_pct"] = f"Top {int(pct * 100)}%"
    res["lift_vs_baseline"] = res["precision"] / base_late_rate
    topk_rows.append(res)

topk_df = pd.DataFrame(topk_rows)[[
    "top_k_pct", "threshold", "alert_rate", "precision",
    "lift_vs_baseline", "recall", "f1", "tp", "fp", "fn", "tn",
]]
topk_df.to_csv(OUT_DIR / "operational_risk_tiers.csv", index=False)

print("\n4. ANALISIS TIER RISIKO OPERASIONAL (TOP-K HIGHEST RISK ORDERS)")
print(topk_df.round(4).to_string(index=False))

# ------------------------------------------------------------------
# 5. KALIBRASI RATA-RATA PROBABILITAS PER BULAN
# ------------------------------------------------------------------
cal_rows = []
for m, g in primary_df.groupby("month"):
    cal_rows.append({
        "month": m,
        "n": len(g),
        "actual_late_rate": g["actual_late"].mean(),
        "mean_pred_prob": g["probability"].mean(),
        "prob_gap": g["probability"].mean() - g["actual_late"].mean(),
        "brier_score": brier_score_loss(g["actual_late"], g["probability"]),
    })
cal_df = pd.DataFrame(cal_rows)
cal_df.to_csv(OUT_DIR / "monthly_calibration.csv", index=False)

print("\n5. KALIBRASI PROBABILITAS PER BULAN (PRIMARY MODEL)")
print(cal_df.round(4).to_string(index=False))

print("\nHasil disimpan ke:", OUT_DIR)
print("Reserved final test TIDAK disentuh atau dievaluasi.")
