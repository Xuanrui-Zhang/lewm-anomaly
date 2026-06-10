"""Score-function sanity checks (Steps 1-2 acceptance criteria).

These load the real frozen Cube checkpoint, so they need the checkpoint file
(and ideally a GPU). They skip cleanly if the checkpoint is absent.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from anomaly.src.model_wrapper import FrozenLeWM, resolve_path
from anomaly.src.scores import latent_score, pixel_score
from anomaly.src.utils import load_config

_CFG = load_config()
_CKPT = resolve_path(_CFG.checkpoint.path)
_HAS_CKPT = _CKPT.exists()
_skip = pytest.mark.skipif(not _HAS_CKPT, reason=f"checkpoint not found: {_CKPT}")


@pytest.fixture(scope="module")
def model():
    return FrozenLeWM(_CFG.checkpoint.path, device=_CFG.checkpoint.device)


def _random_traj(model, T=8):
    """A random nominal-ish trajectory: (T+1, C, H, W) pixels, (T, A) actions."""
    g = torch.Generator().manual_seed(0)
    obs = torch.randint(0, 256, (T + 1, 3, 224, 224), generator=g, dtype=torch.uint8)
    acts = torch.randn(T, model.action_dim, generator=g)
    return obs, acts


@_skip
def test_wrapper_smoke(model):
    """encode + predict_next on zeros run and return the expected shapes."""
    obs = torch.zeros(2, 5, 3, 224, 224)
    acts = torch.zeros(2, 5, model.action_dim)
    z = model.encode(obs)
    assert z.shape == (2, 5, model.latent_dim)
    hat = model.predict_next(z, acts)
    assert hat.shape == (2, 4, model.latent_dim)
    assert torch.isfinite(z).all() and torch.isfinite(hat).all()


@_skip
def test_latent_score_finite_positive(model):
    obs, acts = _random_traj(model)
    s = latent_score(obs, acts, model)
    assert torch.isfinite(torch.tensor(s)) and s > 0


@_skip
def test_jump_increases_both_scores(model):
    obs, acts = _random_traj(model, T=10)
    T = obs.shape[0] - 1
    jumped = obs.clone()
    jumped[T // 2] = obs[0]  # deliberate discontinuity in the middle

    assert latent_score(jumped, acts, model) > latent_score(obs, acts, model)
    assert pixel_score(jumped) > pixel_score(obs)


@_skip
def test_max_ge_mean(model):
    obs, acts = _random_traj(model)
    assert latent_score(obs, acts, model, "max") >= latent_score(obs, acts, model, "mean")
    assert pixel_score(obs, "max") >= pixel_score(obs, "mean")
