"""Unit tests for the (pure-numpy) score aggregation helpers."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from anomaly.src.scores import global_score, local_window_score


def test_global_score_max_and_mean():
    a = np.array([1.0, 5.0, 2.0, 3.0])
    assert global_score(a, "max") == 5.0
    assert global_score(a, "mean") == 2.75


def test_local_window_picks_the_window():
    a = np.array([0.0, 0.0, 9.0, 9.0, 0.0, 0.0])
    # window at the spike
    assert local_window_score(a, ref_t=2, window=2) == 9.0
    # window in the quiet region
    assert local_window_score(a, ref_t=0, window=2) == 0.0


def test_local_window_falls_back_to_max_when_ref_out_of_range():
    a = np.array([1.0, 2.0, 7.0])
    assert local_window_score(a, ref_t=None, window=3) == 7.0
    assert local_window_score(a, ref_t=99, window=3) == 7.0


def test_local_window_clips_at_end():
    a = np.array([0.0, 0.0, 4.0, 8.0])
    # ref near the end: window truncates to available steps -> mean(4, 8) = 6
    assert local_window_score(a, ref_t=2, window=5) == 6.0
