"""Perturbation injection on the OGBCube MuJoCo env, via MuJoCo primitives.

Perturbation families (config: perturbations.<type>):
  visual    -> shift cube 0's geom RGBA color
  physical  -> teleport cube 0 (displace free-joint xy in qpos)
  gravity   -> scale/flip vertical gravity

Intensity -> parameter mappings live in config.yaml and are echoed into each
trajectory's metadata.

OGBCube-single handles:
  - cube 0 free joint:  qpos[14:17] = xyz, qpos[17:21] = quat
  - cube 0 geoms:       env.unwrapped._cube_geom_ids_list[0]
  - gravity:            env.unwrapped._model.opt.gravity  (default [0,0,-9.81])
  - model/data:         env.unwrapped._model / env.unwrapped._data
"""

from __future__ import annotations

import mujoco
import numpy as np

_CUBE0_XYZ_START = 14  # cube-0 free-joint xyz start index in qpos


def snapshot_model_state(env) -> dict:
    """Capture the pristine, mutable model fields a perturbation might change.

    Perturbations mutate the persistent ``_model`` (color / gravity / mass /
    friction), which survives ``reset()``; we restore from this snapshot at the
    start of every rollout so perturbations never leak across trajectories.
    """
    m = env.unwrapped._model
    return {
        "geom_rgba": m.geom_rgba.copy(),
        "body_mass": m.body_mass.copy(),
        "geom_friction": m.geom_friction.copy(),
        "gravity": m.opt.gravity.copy(),
    }


def restore_model_state(env, snap: dict) -> None:
    m = env.unwrapped._model
    m.geom_rgba[:] = snap["geom_rgba"]
    m.body_mass[:] = snap["body_mass"]
    m.geom_friction[:] = snap["geom_friction"]
    m.opt.gravity[:] = snap["gravity"]


def apply_perturbation(
    env,
    ptype: str,        # "visual" | "physical" | "gravity"
    intensity: str,    # "low" | "med" | "high"
    params: dict,      # config["perturbations"] sub-dict
    rng: np.random.Generator,
) -> dict:
    """Mutate the live env in place to inject a perturbation. Returns metadata."""
    u = env.unwrapped
    m, d = u._model, u._data

    if ptype == "physical":
        disp = float(params["physical"]["teleport_disp"][intensity])
        direction = rng.standard_normal(2)
        direction /= np.linalg.norm(direction) + 1e-8
        qpos = d.qpos.copy()
        qpos[_CUBE0_XYZ_START : _CUBE0_XYZ_START + 2] += direction * disp
        u.set_state(qpos, d.qvel.copy())
        mujoco.mj_forward(m, d)
        return {"param": "teleport_disp", "value": disp, "direction": direction.tolist()}

    if ptype == "visual":
        mag = float(params["visual"]["color_shift"][intensity])
        direction = rng.standard_normal(3)
        direction /= np.linalg.norm(direction) + 1e-8
        new_rgb = None
        for gid in u._cube_geom_ids_list[0]:
            rgb = m.geom_rgba[gid, :3].copy()
            new_rgb = np.clip(rgb + direction * mag, 0.0, 1.0)
            m.geom_rgba[gid, :3] = new_rgb
        return {"param": "color_shift", "value": mag,
                "rgb": (new_rgb.tolist() if new_rgb is not None else None)}

    if ptype == "gravity":
        # Upward vertical acceleration (m/s^2): 0 == weightless, 9.81 == inverted.
        up_accel = float(params["gravity"]["up_accel"][intensity])
        m.opt.gravity[2] = up_accel
        mujoco.mj_forward(m, d)
        return {"param": "up_accel", "value": up_accel}

    raise ValueError(f"unknown perturbation type: {ptype!r}")
