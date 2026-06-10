"""Batched trajectory generation for the OGBCube env.

All trajectories (nominal calibration, nominal test, and perturbed) are produced
by the SAME pipeline so calibration/test nominals are exchangeable and the only
difference for perturbed trajectories is the injected perturbation:

  1. take an expert episode's (qpos0, qvel0, raw action sequence) from the dataset
  2. reset the env to that physics state with visuals fixed (variation=[])
  3. replay the expert actions, rendering one frame every `frameskip` env steps
  4. (perturbed only) inject the perturbation once, at model-step `injection_t`

A "model step" is `frameskip` env steps; the action fed to the world model for a
transition is the `frameskip` raw actions stacked into a single vector (matching
how the model was trained: effective action dim = frameskip * raw_action_dim).

Observations are returned as uint8 (T+1, C, H, W) RGB; actions as float32 (T, A).
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np
import torch

import stable_worldmodel as swm

from .perturbations import apply_perturbation, restore_model_state, snapshot_model_state

# cube 0 free-joint qpos is at index 14; nq=21, nv=20 for OGBCube-single.


def make_env(img_size: int = 224, max_episode_steps: int = 400):
    """Construct a single OGBCube env that returns pixel observations."""
    return gym.make(
        "swm/OGBCube-v0",
        env_type="single",
        ob_type="pixels",
        width=img_size,
        height=img_size,
        max_episode_steps=max_episode_steps,
    )


class EpisodeSource:
    """Streams expert (qpos0, qvel0, raw-action) tuples from the Cube dataset.

    Only loads the action/qpos/qvel columns (never the 101 GB pixels column).
    """

    def __init__(self, dataset_name: str, cache_dir: str = "data"):
        self.ds = swm.data.HDF5Dataset(
            dataset_name,
            keys_to_load=["action", "qpos", "qvel"],
            keys_to_cache=[],
            frameskip=1,
            cache_dir=cache_dir,
        )
        col = "episode_idx" if "episode_idx" in self.ds.column_names else "ep_idx"
        self.episode_ids = np.unique(self.ds.get_col_data(col))

    def __len__(self) -> int:
        return len(self.episode_ids)

    def get(self, i: int) -> dict:
        ep = self.ds.load_episode(int(self.episode_ids[i]))
        return {
            "qpos": np.asarray(ep["qpos"], dtype=np.float64),     # (L, 21)
            "qvel": np.asarray(ep["qvel"], dtype=np.float64),     # (L, 20)
            "action": np.asarray(ep["action"], dtype=np.float32), # (L, 5)
            "episode_id": int(self.episode_ids[i]),
        }


def _reset_to_state(env, qpos0: np.ndarray, qvel0: np.ndarray, seed: int) -> None:
    """Reset to a fixed physics state with visuals fixed and the goal marker hidden.

    The goal/target marker's position is randomized on every reset; hiding it
    makes the render a deterministic function of the physics state.
    """
    state = np.concatenate([qpos0, qvel0]).astype(np.float64)
    env.reset(seed=seed, options={"variation": [], "state": state})
    u = env.unwrapped
    # Restore pristine model state so a prior perturbation (color/gravity/mass/
    # friction) never leaks into this trajectory. Snapshot once, lazily.
    if not hasattr(env, "_pristine_model_state"):
        env._pristine_model_state = snapshot_model_state(env)
    else:
        restore_model_state(env, env._pristine_model_state)
    for grp in getattr(u, "_cube_target_geom_ids_list", []):
        for gid in grp:
            u._model.geom_rgba[gid, 3] = 0.0
    mujoco.mj_forward(u._model, u._data)


def rollout_trajectory(
    env,
    episode: dict,
    trajectory_length: int,
    frameskip: int,
    perturbation_type: str = "nominal",   # "nominal" | "visual" | "physical"
    intensity: str | None = None,
    injection_t: int | None = None,
    perturbation_params: dict | None = None,
    seed: int = 0,
) -> dict:
    """Roll out one trajectory; inject a perturbation at injection_t if requested.

    Returns {'observations': uint8 (T+1, C, H, W), 'actions': float32 (T, A),
             'perturbed': bool, 'injection_t': int|None, 'episode_id': int,
             'perturbation_type': str, 'intensity': str|None, 'pert_meta': dict}.
    """
    T, fs = trajectory_length, frameskip
    qpos, qvel, raw_actions = episode["qpos"], episode["qvel"], episode["action"]
    need = T * fs
    if raw_actions.shape[0] < need:
        raise ValueError(
            f"episode too short: have {raw_actions.shape[0]} env steps, need {need}"
        )

    rng = np.random.default_rng(seed)
    perturbed = perturbation_type not in ("nominal", None)
    if perturbed and injection_t is None:
        raise ValueError("injection_t required for perturbed rollouts")

    _reset_to_state(env, qpos[0], qvel[0], seed)
    u = env.unwrapped

    frames = [u.render()]            # frame 0 (env step 0)
    stacked_actions = []
    pert_meta = {}

    for t in range(T):
        if perturbed and t == injection_t:
            pert_meta = apply_perturbation(
                env, perturbation_type, intensity, perturbation_params, rng
            )
        block = raw_actions[t * fs : (t + 1) * fs]   # (fs, 5)
        for k in range(fs):
            env.step(block[k])
        frames.append(u.render())                    # frame t+1
        stacked_actions.append(block.reshape(-1))    # (fs*5,) = (25,)

    obs = np.stack(frames, axis=0)                   # (T+1, H, W, C) uint8
    obs = torch.from_numpy(obs).permute(0, 3, 1, 2).contiguous()  # (T+1, C, H, W)
    actions = torch.from_numpy(np.stack(stacked_actions, axis=0)).float()  # (T, 25)

    return {
        "observations": obs,
        "actions": actions,
        "perturbed": perturbed,
        "injection_t": (int(injection_t) if perturbed else None),
        "episode_id": episode["episode_id"],
        "perturbation_type": perturbation_type,
        "intensity": intensity,
        "pert_meta": pert_meta,
    }


def sample_injection_t(rng: np.random.Generator, T: int, lo: int, hi_margin: int) -> int:
    """Uniform injection time in [lo, T - hi_margin)."""
    hi = T - hi_margin
    if hi <= lo:
        raise ValueError(f"no valid injection window: lo={lo}, hi={hi}, T={T}")
    return int(rng.integers(lo, hi))
