from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "experiments/corrected_tuning/reports/"
    / "corrected_tuned_validation_predictions.csv"
)

OUTPUT = (
    ROOT / "experiments/corrected_tuning/metrics/"
    / "corrected_threshold_evaluation.csv"
)

df = pd.read_csv(INPUT)

thresholds = [
    0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70
]

results = []

for model_name, group in df.groupby("model"):

    y_true = group["actual"].astype(int)
    probability = group["probability_late"]

    for threshold in thresholds:

        y_pred = (probability >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).ravel()

        results.append({
            "model": model_name,
            "threshold": threshold,
            "predicted_late": int(y_pred.sum()),
            "precision": precision_score(
                y_true, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_true, y_pred, zero_division=0
            ),
            "f1": f1_score(
                y_true, y_pred, zero_division=0
            ),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp
        })

result_df = pd.DataFrame(results)

result_df.to_csv(OUTPUT, index=False)

print("\n===== CORRECTED THRESHOLD EVALUATION =====")

for model_name, group in result_df.groupby("model"):
    print(f"\n--- {model_name.upper()} ---")
    print(
        group.drop(columns="model")
        .round(4)
        .to_string(index=False)
    )

print("\nFile tersimpan:", OUTPUT)
