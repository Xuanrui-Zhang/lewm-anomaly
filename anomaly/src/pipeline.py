"""Shared rollout -> per-step-score caching used by the caching scripts.

We cache *sufficient statistics* (per-step latent and pixel score arrays) rather
than raw frames: all downstream scores (global max/mean and local-window) are
functions of these, and it keeps the cache ~0.5 MB instead of ~17 GB.
"""

from __future__ import annotations

import numpy as np

from .model_wrapper import FrozenLeWM
from .rollout import (
    EpisodeSource,
    make_env,
    rollout_trajectory,
    sample_injection_t,
)
from .scores import per_step_scores


def setup(cfg):
    """Build the frozen model, the env, and the expert-episode source."""
    E = cfg._raw["eval"]
    model = FrozenLeWM(cfg.checkpoint.path, cfg.checkpoint.device)
    env = make_env(E["img_size"])
    src = EpisodeSource(cfg._raw["data"]["dataset_name"], cache_dir="data")
    return model, env, src


def nominal_record(model, env, src, episode_index, ref_t, cfg) -> dict:
    """Roll out a nominal trajectory and return its cached per-step stats."""
    E = cfg._raw["eval"]
    tr = rollout_trajectory(
        env, src.get(episode_index), E["trajectory_length"], E["frameskip"],
        perturbation_type="nominal", seed=episode_index,
    )
    lat, pix = per_step_scores(tr["observations"], tr["actions"], model)
    return {"latent_ps": lat, "pixel_ps": pix, "ref_t": int(ref_t),
            "episode_id": tr["episode_id"]}


def perturbed_record(model, env, src, episode_index, ptype, intensity, seed, cfg) -> dict:
    """Roll out a perturbed trajectory and return its cached per-step stats."""
    E = cfg._raw["eval"]
    P = cfg._raw["perturbations"]
    rng = np.random.default_rng((seed + 1) * 100003 + episode_index)
    inj = sample_injection_t(rng, E["trajectory_length"], P["injection_lo"],
                             P["injection_hi_margin"])
    tr = rollout_trajectory(
        env, src.get(episode_index), E["trajectory_length"], E["frameskip"],
        perturbation_type=ptype, intensity=intensity, injection_t=inj,
        perturbation_params=P, seed=(seed + 1) * 100003 + episode_index,
    )
    lat, pix = per_step_scores(tr["observations"], tr["actions"], model)
    return {"latent_ps": lat, "pixel_ps": pix, "ref_t": int(inj),
            "episode_id": tr["episode_id"]}
