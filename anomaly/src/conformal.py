"""Split-conformal threshold + empirical Type-I check.

Non-parametric: a sort and a quantile. No model, no training.
"""

from __future__ import annotations

import numpy as np


def split_conformal_threshold(
    calibration_scores: np.ndarray,
    alpha: float = 0.05,
) -> float:
    """Split-conformal threshold tau_hat = S_(ceil((1-alpha)*(n+1))).

    S_(k) is the k-th order statistic (1-indexed). Under exchangeability of the
    calibration and test nominal scores:

        P(S_test > tau_hat | nominal) <= alpha
    """
    scores = np.asarray(calibration_scores, dtype=np.float64)
    n = len(scores)
    k = int(np.ceil((1 - alpha) * (n + 1)))
    if k > n:
        raise ValueError(
            f"alpha={alpha} too small for n={n}; need n >= ceil(1/alpha) - 1"
        )
    return float(np.sort(scores)[k - 1])  # 1-indexed -> 0-indexed


def empirical_type_one_rate(
    test_nominal_scores: np.ndarray,
    threshold: float,
) -> float:
    """Empirical false-positive rate on held-out nominal trajectories."""
    scores = np.asarray(test_nominal_scores, dtype=np.float64)
    return float((scores > threshold).mean())
