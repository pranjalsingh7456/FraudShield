from __future__ import annotations

from src.models.evaluate import evaluate_binary


def calculate_live_performance(y_true, probabilities, threshold: float):
    return evaluate_binary(y_true, probabilities, threshold=threshold)
