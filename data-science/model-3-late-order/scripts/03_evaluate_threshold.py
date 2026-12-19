from pathlib import Path
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score
)

ROOT = Path("data-science/model-3-late-order")

INPUT_PATH = ROOT / "results/reports/validation_predictions.csv"
OUTPUT_PATH = ROOT / "results/metrics/threshold_evaluation.csv"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_PATH)

thresholds = [
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70
]

results = []

print("===== VALIDATION THRESHOLD EVALUATION =====")

for model_name, group in df.groupby("model"):

    y_true = group["actual"]
    probabilities = group["probability_late"]

    prevalence = y_true.mean()
    pr_auc = average_precision_score(
        y_true, probabilities
    )

    print(f"\nMODEL: {model_name}")
    print("Jumlah data:", len(group))
    print("Baseline PR-AUC:", round(prevalence, 4))
    print("Model PR-AUC:", round(pr_auc, 4))

    for threshold in thresholds:

        y_pred = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).ravel()

        results.append({
            "model": model_name,
            "threshold": threshold,
            "baseline_pr_auc": prevalence,
            "pr_auc": pr_auc,
            "precision": precision_score(
                y_true, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_true, y_pred, zero_division=0
            ),
            "f1": f1_score(
                y_true, y_pred, zero_division=0
            ),
            "predicted_late": int(y_pred.sum()),
            "true_positive": int(tp),
            "false_negative": int(fn),
            "false_positive": int(fp),
            "true_negative": int(tn)
        })

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n===== HASIL THRESHOLD =====")

for model_name, group in result_df.groupby("model"):
    print(f"\n--- {model_name.upper()} ---")
    print(
        group[
            [
                "threshold",
                "precision",
                "recall",
                "f1",
                "predicted_late",
                "false_negative",
                "false_positive"
            ]
        ].round(4).to_string(index=False)
    )

print("\nFile tersimpan:", OUTPUT_PATH)
print("Evaluasi selesai. Test set tidak digunakan.")

