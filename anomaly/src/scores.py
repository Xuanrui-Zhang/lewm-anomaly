"""Latent and pixel anomaly-score functions.

Both return a single trajectory-level scalar (max or mean over per-step scores).
Per-step variants are exposed too for windowed scoring without re-encoding.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .model_wrapper import FrozenLeWM


def _aggregate(per_step: Tensor, aggregation: str) -> float:
    if aggregation == "max":
        return per_step.max().item()
    if aggregation == "mean":
        return per_step.mean().item()
    raise ValueError(f"unknown aggregation: {aggregation!r}")


@torch.no_grad()
def latent_score_per_step(
    observations: Tensor,  # (T+1, C, H, W)
    actions: Tensor,       # (T, A)
    model: FrozenLeWM,
) -> Tensor:
    """Per-step latent prediction error s_t = ||z_{t+1} - hat_z_{t+1}||^2, (T,)."""
    z = model.encode(observations.unsqueeze(0))[0]                       # (T+1, D)
    hat_z = model.predict_next(z.unsqueeze(0), actions.unsqueeze(0))[0]  # (T, D)
    return ((z[1:] - hat_z) ** 2).sum(dim=-1)                            # (T,)


@torch.no_grad()
def latent_score(
    observations: Tensor,  # (T+1, C, H, W)
    actions: Tensor,       # (T, A)
    model: FrozenLeWM,
    aggregation: str = "max",
) -> float:
    """Trajectory-level latent anomaly score."""
    return _aggregate(latent_score_per_step(observations, actions, model), aggregation)


def pixel_score_per_step(observations: Tensor) -> Tensor:
    """Per-step inter-frame MSE s_t = ||o_{t+1} - o_t||^2 / (C*H*W), (T,)."""
    diff = (observations[1:].float() - observations[:-1].float()) ** 2
    return diff.mean(dim=(-1, -2, -3))  # (T,) — normalized by C*H*W


def pixel_score(
    observations: Tensor,  # (T+1, C, H, W), uint8 or float in [0, 1]
    aggregation: str = "max",
) -> float:
    """Trajectory-level pixel (inter-frame MSE) baseline score."""
    return _aggregate(pixel_score_per_step(observations), aggregation)


@torch.no_grad()
def per_step_scores(observations: Tensor, actions: Tensor, model: FrozenLeWM):
    """Compute both per-step score arrays in one pass (the cached sufficient stats).

    Returns (latent_per_step (T,), pixel_per_step (T,)) as numpy float32 arrays.
    """
    lat = latent_score_per_step(observations, actions, model).float().cpu().numpy()
    pix = pixel_score_per_step(observations).float().cpu().numpy()
    return lat, pix


def local_window_score(per_step, ref_t: int, window: int) -> float:
    """Localized score: mean of per-step scores over [ref_t, ref_t + window).

    ref_t is the reference step (the injection time for perturbed trajectories, a
    matched random step for nominal). Falls back to the trajectory max if ref_t is
    out of range.
    """
    import numpy as np

    a = np.asarray(per_step)
    if ref_t is None or ref_t < 0 or ref_t >= len(a):
        return float(a.max())
    seg = a[ref_t : ref_t + window]
    return float(seg.mean()) if len(seg) > 0 else float(a.max())


def global_score(per_step, aggregation: str = "max") -> float:
    """Global trajectory aggregate of a cached per-step score array."""
    import numpy as np

    a = np.asarray(per_step)
    return float(a.max()) if aggregation == "max" else float(a.mean())
