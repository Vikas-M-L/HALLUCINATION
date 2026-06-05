"""
Evaluation metrics: F1, Precision, Recall, ECE, and Latency stats.
"""

import numpy as np
from typing import List, Dict
from sklearn.metrics import f1_score, precision_score, recall_score


def compute_classification_metrics(
    preds: List[int], labels: List[int]
) -> Dict[str, float]:
    """
    Compute binary classification metrics.
    preds/labels: 1 = VERIFIED (true), 0 = HALLUCINATION FLAGGED
    ABSTAINED predictions are treated as 0 (flagged) for conservative evaluation.
    """
    p = precision_score(labels, preds, zero_division=0)
    r = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
    }


def compute_ece(confidences: List[float], labels: List[int], n_bins: int = 10) -> float:
    """
    Expected Calibration Error (ECE).
    confidences: predicted probability of being VERIFIED, range [0, 1].
    labels: ground truth (1 = VERIFIED, 0 = HALLUCINATION).
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = [lo <= c < hi for c in confidences]
        if not any(mask):
            continue
        bin_conf = np.mean([c for c, m in zip(confidences, mask) if m])
        bin_acc = np.mean([l for l, m in zip(labels, mask) if m])
        bin_count = sum(mask)
        ece += (bin_count / n) * abs(bin_conf - bin_acc)
    return round(float(ece), 4)


def latency_stats(times_seconds: List[float]) -> Dict[str, float]:
    """Summarise per-sample latency measurements."""
    arr = np.array(times_seconds)
    return {
        "mean_s": round(float(arr.mean()), 3),
        "median_s": round(float(np.median(arr)), 3),
        "p90_s": round(float(np.percentile(arr, 90)), 3),
        "p99_s": round(float(np.percentile(arr, 99)), 3),
        "min_s": round(float(arr.min()), 3),
        "max_s": round(float(arr.max()), 3),
    }


def verdict_to_binary(verdict: str) -> int:
    """Convert verdict string to binary label (1=verified, 0=hallucination/abstained)."""
    from pipeline.decision import VERDICT_VERIFIED
    return 1 if verdict == VERDICT_VERIFIED else 0
