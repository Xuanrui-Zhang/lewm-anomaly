"""Step 5 — cache perturbed trajectories' per-step scores.

For each (perturbation_type, intensity, seed) cell, rolls out num_test_perturbed
trajectories on a fixed pool of expert episodes (disjoint from the nominal pool),
injecting the perturbation at a random time per (seed, episode). Caches per-step
latent/pixel scores + the injection time (the local detector's reference window).

Usage: python anomaly/scripts/02_cache_perturbed.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from anomaly.src.pipeline import perturbed_record, setup
from anomaly.src.utils import load_config, setup_logging


def main():
    cfg = load_config()
    E, D = cfg._raw["eval"], cfg._raw["data"]
    P = cfg._raw["perturbations"]
    T = E["trajectory_length"]
    n_per = D["num_test_perturbed"]

    # Perturbed episodes: a fixed pool disjoint from the nominal pool
    # [0, num_calibration + num_test_nominal).
    pool_start = D["num_calibration"] + D["num_test_nominal"]
    episodes = list(range(pool_start, pool_start + n_per))

    out_root = Path(D["cache_dir"]) / "perturbed"
    out_root.mkdir(parents=True, exist_ok=True)
    log = setup_logging(Path("anomaly/outputs/run.log"))

    types, intensities, seeds = P["types"], P["intensities"], P["seeds"]
    n_cells = len(types) * len(intensities) * len(seeds)
    log.info(f"[02_cache_perturbed] {n_cells} cells x {n_per} = "
             f"{n_cells * n_per} trajectories (T={T})")

    model, env, src = setup(cfg)

    recs = []
    for ptype in types:
        for inten in intensities:
            for seed in seeds:
                lat = np.zeros((n_per, T), np.float32)
                pix = np.zeros((n_per, T), np.float32)
                inj = np.zeros(n_per, np.int64)
                ep_id = np.zeros(n_per, np.int64)
                for j, ep in enumerate(episodes):
                    r = perturbed_record(model, env, src, ep, ptype, inten, seed, cfg)
                    lat[j], pix[j], inj[j], ep_id[j] = r["latent_ps"], r["pixel_ps"], r["ref_t"], r["episode_id"]
                cell_dir = out_root / ptype / inten / f"seed{seed}"
                cell_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cell_dir / "scores.npz", latent_ps=lat,
                                    pixel_ps=pix, ref_t=inj, episode_id=ep_id)
                log.info(f"  {ptype}-{inten}-seed{seed}: inj_t mean/std="
                         f"{inj.mean():.1f}/{inj.std():.1f}")
                recs.append((ptype, inten, seed))
    log.info(f"[02_cache_perturbed] saved {len(recs)} cells to {out_root}")


if __name__ == "__main__":
    main()
