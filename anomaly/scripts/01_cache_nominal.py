"""Step 4 — cache nominal trajectories' per-step scores.

Rolls out num_calibration + num_test_nominal nominal trajectories (expert-action
replay through the env), assigns each a random reference window (for the local
detector), and caches per-step latent/pixel scores. Deterministic split by index:
first num_calibration -> calibration, next num_test_nominal -> test.

Usage: python anomaly/scripts/01_cache_nominal.py [--seed 0]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from anomaly.src.pipeline import nominal_record, setup
from anomaly.src.rollout import sample_injection_t
from anomaly.src.utils import load_config, setup_logging


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    seed = args.seed if args.seed is not None else cfg.seed
    E, D = cfg._raw["eval"], cfg._raw["data"]
    P = cfg._raw["perturbations"]
    T = E["trajectory_length"]

    out_dir = Path(D["cache_dir"]) / "nominal"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = setup_logging(Path("anomaly/outputs/run.log"))

    n_cal, n_test = D["num_calibration"], D["num_test_nominal"]
    N = n_cal + n_test
    log.info(f"[01_cache_nominal] rolling out {N} nominal trajectories (T={T})")

    model, env, src = setup(cfg)
    ref_rng = np.random.default_rng(seed)

    lat = np.zeros((N, T), np.float32)
    pix = np.zeros((N, T), np.float32)
    ref_t = np.zeros(N, np.int64)
    ep_id = np.zeros(N, np.int64)
    split = np.array(["calibration"] * n_cal + ["test"] * n_test)

    for i in range(N):
        rt = sample_injection_t(ref_rng, T, P["injection_lo"], P["injection_hi_margin"])
        rec = nominal_record(model, env, src, i, rt, cfg)
        lat[i], pix[i], ref_t[i], ep_id[i] = rec["latent_ps"], rec["pixel_ps"], rec["ref_t"], rec["episode_id"]
        if (i + 1) % 100 == 0:
            log.info(f"  {i + 1}/{N}")

    np.savez_compressed(out_dir / "nominal.npz", latent_ps=lat, pixel_ps=pix,
                        ref_t=ref_t, episode_id=ep_id, split=split)
    lengths = np.full(N, T)  # fixed-length by construction
    (out_dir / "split.json").write_text(json.dumps(
        {"num_calibration": n_cal, "num_test_nominal": n_test, "seed": seed,
         "calibration_idx": list(range(n_cal)),
         "test_idx": list(range(n_cal, N))}, indent=2))
    log.info(f"[01_cache_nominal] saved {N} records to {out_dir/'nominal.npz'} | "
             f"traj length mean/std = {lengths.mean():.1f}/{lengths.std():.1f} (fixed)")


if __name__ == "__main__":
    main()
