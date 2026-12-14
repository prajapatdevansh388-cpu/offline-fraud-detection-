import numpy as np
from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    auc,
)


def evaluate_pipeline(y_true, y_scores, threshold=0.5):
    """Compute production fraud-detection metrics from continuous risk scores.

    Returns a dict of metrics and prints a formatted report.
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    y_pred = (y_scores >= threshold).astype(int)

    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = auc(recall, precision)

    metrics = {
        "pr_auc": pr_auc,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "fraud_detected": int(((y_pred == 1) & (y_true == 1)).sum()),
        "fraud_total": int((y_true == 1).sum()),
        "false_alarms": int(((y_pred == 1) & (y_true == 0)).sum()),
    }

    print("\n--- Evaluation Report ---")
    print(f"PR-AUC:      {metrics['pr_auc']:.4f}")
    print(f"Precision:   {metrics['precision']:.4f}")
    print(f"Recall:      {metrics['recall']:.4f}")
    print(f"F1-score:    {metrics['f1']:.4f}")
    print(
        f"Fraud caught: {metrics['fraud_detected']}/{metrics['fraud_total']} "
        f"| False alarms on legit: {metrics['false_alarms']}"
    )
    return metrics
