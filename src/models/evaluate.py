from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    precision_recall_curve, recall_score, roc_auc_score, average_precision_score,
)


def evaluate_binary(y_true, probabilities, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) > 1 else 0.0,
        "pr_auc": float(average_precision_score(y_true, probabilities)) if len(np.unique(y_true)) > 1 else 0.0,
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "threshold": float(threshold),
        "tn": float(tn), "fp": float(fp), "fn": float(fn), "tp": float(tp),
    }
    return metrics


def optimize_threshold(y_true, probabilities, low_max: float = 0.30, min_high_threshold: float = 0.50, step: float = 0.01):
    thresholds = np.arange(max(low_max + step, 0.01), 0.991, step)
    rows = []
    best = None
    for threshold in thresholds:
        metrics = evaluate_binary(y_true, probabilities, threshold=float(threshold))
        rows.append(metrics)
        if best is None or metrics["f1"] > best["f1"]:
            best = metrics
    if best is None:
        raise ValueError("Unable to optimize threshold.")
    high_threshold = max(float(best["threshold"]), float(min_high_threshold), float(low_max + step))
    return high_threshold, pd.DataFrame(rows)
