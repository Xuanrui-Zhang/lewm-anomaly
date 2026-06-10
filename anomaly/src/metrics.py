"""AUROC and calibration diagnostics.

AUROC is computed one-sided (higher score == more anomalous), with the
perturbed trajectories as positives and the held-out nominal as negatives.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def auroc(positive_scores: np.ndarray, negative_scores: np.ndarray) -> float:
    """AUROC of positive (perturbed) vs negative (nominal) anomaly scores.

    Returns NaN if either group is empty (no valid comparison).
    """
    pos = np.asarray(positive_scores, dtype=np.float64)
    neg = np.asarray(negative_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    y_true = np.concatenate([np.ones_like(pos), np.zeros_like(neg)])
    y_score = np.concatenate([pos, neg])
    return float(roc_auc_score(y_true, y_score))


def detection_rate_at_threshold(scores: np.ndarray, threshold: float) -> float:
    """Fraction of trajectories flagged anomalous at the conformal threshold."""
    s = np.asarray(scores, dtype=np.float64)
    return float((s > threshold).mean())
