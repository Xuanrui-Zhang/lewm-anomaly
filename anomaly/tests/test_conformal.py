"""Split-conformal calibration sanity checks."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from anomaly.src.conformal import empirical_type_one_rate, split_conformal_threshold


def test_threshold_is_an_order_statistic():
    scores = np.arange(100, dtype=float)  # 0..99
    tau = split_conformal_threshold(scores, alpha=0.05)
    # k = ceil(0.95 * 101) = 96 -> 96th order statistic (1-indexed) = scores[95] = 95
    assert tau == 95.0


def test_threshold_raises_when_alpha_too_small():
    scores = np.arange(10, dtype=float)
    with pytest.raises(ValueError):
        split_conformal_threshold(scores, alpha=0.0001)  # needs n >= ~9999


def test_marginal_coverage_holds_empirically():
    """Across many exchangeable draws, the false-positive rate stays <= alpha (+noise)."""
    rng = np.random.default_rng(0)
    alpha, n_cal, n_test, trials = 0.05, 500, 500, 400
    rates = []
    for _ in range(trials):
        cal = rng.standard_normal(n_cal)
        test = rng.standard_normal(n_test)
        tau = split_conformal_threshold(cal, alpha=alpha)
        rates.append(empirical_type_one_rate(test, tau))
    mean_rate = float(np.mean(rates))
    # The conformal guarantee is on the *expected* FPR; it should sit at/below alpha.
    assert mean_rate <= alpha + 0.01, f"mean FPR {mean_rate:.4f} exceeds alpha={alpha}"


def test_empirical_rate_monotone_in_threshold():
    scores = np.linspace(0, 1, 1000)
    assert empirical_type_one_rate(scores, 0.9) < empirical_type_one_rate(scores, 0.1)
