"""Steps 6-7 — compute scores, split-conformal calibration, AUROC.

Reads the cached per-step sufficient stats (Steps 4-5) and produces:
  outputs/scores/scores.csv     one row per trajectory, all four score functions
  outputs/tables/results.csv    per (score_function, type, intensity, seed): AUROC,
                                detection rate at tau, conformal threshold, emp. alpha
  outputs/figures/score_distributions.png

Four score functions are evaluated:
  latent_local, pixel_local    local window at the violation instant (PRIMARY)
  latent_global, pixel_global  global trajectory max (contrast; ~0.5 by design)

Usage: python anomaly/scripts/03_calibrate_eval.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from anomaly.src.conformal import empirical_type_one_rate, split_conformal_threshold
from anomaly.src.metrics import auroc, detection_rate_at_threshold
from anomaly.src.scores import global_score, local_window_score
from anomaly.src.utils import load_config, setup_logging

SCORE_FUNCS = ["latent_local", "pixel_local", "latent_global", "pixel_global"]


def _scores_for_row(latent_ps, pixel_ps, ref_t, window):
    return {
        "latent_local": local_window_score(latent_ps, int(ref_t), window),
        "pixel_local": local_window_score(pixel_ps, int(ref_t), window),
        "latent_global": global_score(latent_ps, "max"),
        "pixel_global": global_score(pixel_ps, "max"),
    }


def main():
    cfg = load_config()
    E, D = cfg._raw["eval"], cfg._raw["data"]
    P = cfg._raw["perturbations"]
    alpha = cfg._raw["calibration"]["alpha"]
    window = E["local_window"]
    cache = Path(D["cache_dir"])
    log = setup_logging(Path("anomaly/outputs/run.log"))

    # ---- load nominal ----
    nom = np.load(cache / "nominal" / "nominal.npz", allow_pickle=True)
    rows = []
    for i in range(len(nom["latent_ps"])):
        s = _scores_for_row(nom["latent_ps"][i], nom["pixel_ps"][i], nom["ref_t"][i], window)
        cond = "nominal_calibration" if nom["split"][i] == "calibration" else "nominal_test"
        rows.append({"trajectory_id": f"nom_{i}", "condition": cond,
                     "perturbation_type": "none", "intensity": "none", "seed": -1, **s})

    # ---- load perturbed ----
    for ptype in P["types"]:
        for inten in P["intensities"]:
            for seed in P["seeds"]:
                f = cache / "perturbed" / ptype / inten / f"seed{seed}" / "scores.npz"
                d = np.load(f)
                for j in range(len(d["latent_ps"])):
                    s = _scores_for_row(d["latent_ps"][j], d["pixel_ps"][j], d["ref_t"][j], window)
                    rows.append({"trajectory_id": f"{ptype}_{inten}_s{seed}_{j}",
                                 "condition": "perturbed", "perturbation_type": ptype,
                                 "intensity": inten, "seed": seed, **s})

    df = pd.DataFrame(rows)
    (cache.parent / "scores").mkdir(parents=True, exist_ok=True)
    Path("anomaly/outputs/scores").mkdir(parents=True, exist_ok=True)
    df.to_csv("anomaly/outputs/scores/scores.csv", index=False)
    log.info(f"[03] scores.csv: {len(df)} rows "
             f"(nominal_cal={ (df.condition=='nominal_calibration').sum() }, "
             f"nominal_test={ (df.condition=='nominal_test').sum() }, "
             f"perturbed={ (df.condition=='perturbed').sum() })")

    cal = df[df.condition == "nominal_calibration"]
    test_nom = df[df.condition == "nominal_test"]
    pert = df[df.condition == "perturbed"]

    # ---- calibrate + evaluate per score function ----
    results = []
    thresholds, emp_alphas = {}, {}
    for sf in SCORE_FUNCS:
        tau = split_conformal_threshold(cal[sf].to_numpy(), alpha=alpha)
        ea = empirical_type_one_rate(test_nom[sf].to_numpy(), tau)
        thresholds[sf], emp_alphas[sf] = tau, ea
        neg = test_nom[sf].to_numpy()
        for ptype in P["types"]:
            for inten in P["intensities"]:
                for seed in P["seeds"]:
                    cell = pert[(pert.perturbation_type == ptype) &
                                (pert.intensity == inten) & (pert.seed == seed)]
                    pos = cell[sf].to_numpy()
                    results.append({
                        "score_function": sf, "perturbation_type": ptype,
                        "intensity": inten, "seed": seed,
                        "auroc": auroc(pos, neg),
                        "detection_rate_at_tau": detection_rate_at_threshold(pos, tau),
                        "conformal_threshold": tau, "empirical_alpha": ea})
    res = pd.DataFrame(results)
    Path("anomaly/outputs/tables").mkdir(parents=True, exist_ok=True)
    res.to_csv("anomaly/outputs/tables/results.csv", index=False)
    log.info(f"[03] results.csv: {len(res)} rows")
    for sf in SCORE_FUNCS:
        log.info(f"   {sf:14s} tau={thresholds[sf]:.4g}  empirical_alpha={emp_alphas[sf]:.3f} "
                 f"(target {alpha})")

    # ---- score-distribution figure ----
    _plot_distributions(df, P, cfg)
    log.info("[03] wrote outputs/figures/score_distributions.png")


def _plot_distributions(df, P, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Path("anomaly/outputs/figures").mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    cal = df[df.condition == "nominal_calibration"]["latent_local"]
    for ax, sf, title in [(axes[0], "latent_local", "Latent (local) score"),
                          (axes[1], "pixel_local", "Pixel (local) score")]:
        nomv = df[df.condition.str.startswith("nominal")][sf]
        ax.hist(nomv, bins=40, alpha=0.5, density=True, label="nominal", color="gray")
        for ptype in P["types"]:
            hi = df[(df.perturbation_type == ptype) & (df.intensity == "high")][sf]
            ax.hist(hi, bins=40, alpha=0.4, density=True, label=f"{ptype}-high")
        ax.set_title(title); ax.set_xlabel("score"); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("anomaly/outputs/figures/score_distributions.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
