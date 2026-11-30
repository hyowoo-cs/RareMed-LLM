"""Evaluation metrics."""

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from typing import List

def compute_metrics(y_true: List, y_pred: List) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0)
    }

def print_metrics(results: dict, label: str = "Results"):
    print(f"\n=== {label} ===")
    for k, v in results.items():
        print(f"{k.capitalize():12} {v:.3f}")
