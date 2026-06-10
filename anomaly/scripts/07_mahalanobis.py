"""Diagonal-Mahalanobis pixel baseline vs LeWM latent.

Compares three local (k=1) detectors on identical fresh rollouts:
  latent       LeWM one-step latent prediction error
  pixel_mse    inter-frame MSE (uniform per-pixel weight)
  pixel_maha   inter-frame diff whitened by nominal per-pixel variance (floor q)

N=100/cell x 3 seeds -> AUROC reported as mean +/- SD over seeds. Also sweeps the
variance floor q (0=full whitening ... ->1 == MSE). Emits a table, CSV, and figure.

Disjoint episode pools: var [0,150)  test-nominal [150,550)  perturbed [2000,2100).

Usage: python anomaly/scripts/07_mahalanobis.py
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from anomaly.src.metrics import auroc
from anomaly.src.model_wrapper import FrozenLeWM
from anomaly.src.rollout import EpisodeSource, make_env, rollout_trajectory, sample_injection_t
from anomaly.src.scores import latent_score_per_step
from anomaly.src.utils import load_config, setup_logging

N_VAR, N_TEST, N_PERT = 150, 400, 100
SEEDS = [0, 1, 2]
FLOOR_QS = [0.0, 0.5, 0.8, 0.95]
HEADLINE_FLOOR = 0.5  # representative Mahalanobis floor for the headline table/figure
PERT_POOL_START = 2000  # disjoint from nominal pool [0, 1000)
TEAL, ORANGE, PURPLE = "#1b9e9e", "#e6820a", "#7a5fb0"
RED, GRAY_DARK, GRAY_LIGHT = "#d62728", "#595959", "#b0b0b0"  # ours (red) vs baselines (gray)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure-only", action="store_true",
                    help="regenerate figure/table from the cached results CSV (no rollouts)")
    args = ap.parse_args()

    cfg = load_config()
    E, P = cfg._raw["eval"], cfg._raw["perturbations"]
    T, fs = E["trajectory_length"], E["frameskip"]
    lo, him = P["injection_lo"], P["injection_hi_margin"]
    log = setup_logging(Path("anomaly/outputs/run.log"))

    if args.figure_only:
        res = pd.read_csv("anomaly/outputs/tables/mahalanobis_results.csv")
        _report(res, P, HEADLINE_FLOOR)
        _figure(res, P, HEADLINE_FLOOR, cfg)
        _latex(res, P, HEADLINE_FLOOR)
        print("[E3] regenerated figure + table from cached results")
        return

    model = FrozenLeWM(cfg.checkpoint.path, cfg.checkpoint.device)
    env = make_env(E["img_size"])
    src = EpisodeSource(cfg._raw["data"]["dataset_name"], cache_dir="data")

    def frame_diff2(obs):
        d = (obs[1:].float() - obs[:-1].float()) ** 2
        return d.reshape(d.shape[0], -1).numpy()

    # ---- diagonal variance of frame differences over nominal ----
    t0 = time.time()
    ssum = None; cnt = 0
    for i in range(N_VAR):
        d2 = frame_diff2(rollout_trajectory(env, src.get(i), T, fs, "nominal", seed=i)["observations"])
        ssum = d2.sum(0) if ssum is None else ssum + d2.sum(0)
        cnt += d2.shape[0]
    var = ssum / cnt
    var_eff = {q: np.maximum(var, np.quantile(var, q)) + 1e-3 for q in FLOOR_QS}
    maha_funcs = [f"maha_q{q}" for q in FLOOR_QS]
    funcs = ["latent", "pixel_mse"] + maha_funcs
    log.info(f"[E3] variance estimated on {N_VAR} traj ({cnt} steps) in {time.time()-t0:.0f}s")

    def scores(obs, acts):
        d2 = frame_diff2(obs)
        out = {"latent": latent_score_per_step(obs, acts, model).cpu().numpy(),
               "pixel_mse": d2.mean(1)}
        for q in FLOOR_QS:
            out[f"maha_q{q}"] = (d2 / var_eff[q]).mean(1)
        return out

    def local(a, t):
        return float(a[t]) if (t is not None and 0 <= t < len(a)) else float(a.max())

    # ---- nominal-test negatives (shared across seeds) ----
    rng = np.random.default_rng(0)
    neg = {f: [] for f in funcs}
    for i in range(150, 150 + N_TEST):
        s = scores(*_t(rollout_trajectory(env, src.get(i), T, fs, "nominal", seed=i)))
        rt = sample_injection_t(rng, T, lo, him)
        for f in funcs:
            neg[f].append(local(s[f], rt))
    neg = {f: np.array(v) for f, v in neg.items()}
    log.info(f"[E3] {N_TEST} nominal-test negatives cached")

    # ---- perturbed cells x seeds -> per-seed AUROC ----
    recs = []
    for ptype in P["types"]:
        for inten in P["intensities"]:
            for seed in SEEDS:
                pos = {f: [] for f in funcs}
                for j in range(N_PERT):
                    ep = PERT_POOL_START + j
                    rg = np.random.default_rng((seed + 1) * 100003 + ep)
                    inj = sample_injection_t(rg, T, lo, him)
                    s = scores(*_t(rollout_trajectory(env, src.get(ep), T, fs, ptype, inten,
                                                      inj, P, seed=(seed + 1) * 100003 + ep)))
                    for f in funcs:
                        pos[f].append(local(s[f], inj))
                for f in funcs:
                    recs.append({"score_function": f, "perturbation_type": ptype,
                                 "intensity": inten, "seed": seed,
                                 "auroc": auroc(np.array(pos[f]), neg[f])})
            log.info(f"[E3] {ptype}-{inten} done")

    res = pd.DataFrame(recs)
    Path("anomaly/outputs/tables").mkdir(parents=True, exist_ok=True)
    res.to_csv("anomaly/outputs/tables/mahalanobis_results.csv", index=False)

    _report(res, P, HEADLINE_FLOOR)
    _figure(res, P, HEADLINE_FLOOR, cfg)
    _latex(res, P, HEADLINE_FLOOR)
    log.info("[E3] wrote mahalanobis_results.csv, mahalanobis_bars.{pdf,png}, mahalanobis_table.tex")


def _t(tr):
    return tr["observations"], tr["actions"]


def _ms(res, sf, t, i):
    g = res[(res.score_function == sf) & (res.perturbation_type == t) & (res.intensity == i)].auroc
    return g.mean(), g.std(ddof=0)


def _report(res, P, q):
    mh = f"maha_q{q}"
    print(f"\nE3 — local (k=1) AUROC, mean ± SD over {res.seed.nunique()} seeds:")
    print(f"{'cell':16s}{'latent':>14s}{'pixel-MSE':>14s}{'pixel-Maha':>14s}")
    for t in P["types"]:
        for i in P["intensities"]:
            l, p, m = (_ms(res, "latent", t, i), _ms(res, "pixel_mse", t, i), _ms(res, mh, t, i))
            print(f"{t}-{i:5s}  {l[0]:.2f}±{l[1]:.2f}   {p[0]:.2f}±{p[1]:.2f}   {m[0]:.2f}±{m[1]:.2f}")
    phys = lambda sf: res[(res.score_function == sf) & (res.perturbation_type == "physical")].auroc.mean()
    maha_cols = [c for c in res.score_function.unique() if c.startswith("maha")]
    print(f"\nmean physical: latent={phys('latent'):.3f}  pixel-MSE={phys('pixel_mse'):.3f}  "
          + "  ".join(f"{f}={phys(f):.3f}" for f in maha_cols))


def _intervention_label(P, t, i):
    """Concrete intervention description for the x-axis (read from config)."""
    if t == "visual":
        return f"visual\nΔcolor {P['visual']['color_shift'][i]:.2f}"
    if t == "physical":
        return f"physical\nteleport {P['physical']['teleport_disp'][i] * 100:.0f} cm"
    if t == "gravity":
        v = P["gravity"]["up_accel"][i]
        desc = "weightless" if v == 0 else f"invert ×{v / 9.81:.0f}"
        return f"gravity\n{desc}"
    return f"{t}\n{i}"


def _figure(res, P, q, cfg):
    mh = f"maha_q{q}"
    cells = [(t, i) for t in P["types"] for i in P["intensities"]]
    x = np.arange(len(cells)); w = 0.27
    fig, ax = plt.subplots(figsize=(13, 5.4))
    for off, sf, c, lab in [(-w, "latent", RED, "LeWM latent (ours)"),
                            (0.0, "pixel_mse", GRAY_DARK, "pixel-MSE"),
                            (w, mh, GRAY_LIGHT, f"pixel-Mahalanobis (q={q})")]:
        m = [_ms(res, sf, t, i)[0] for t, i in cells]
        s = [_ms(res, sf, t, i)[1] for t, i in cells]
        ax.bar(x + off, m, w, yerr=s, capsize=3, label=lab, color=c)
    ax.axhline(0.5, ls="--", color="k", lw=1, label="random")
    ax.set_xticks(x)
    ax.set_xticklabels([_intervention_label(P, t, i) for t, i in cells], fontsize=9)
    ax.set_ylabel("AUC-ROC"); ax.set_ylim(0.4, 1.0)
    ax.set_title("LeWM latent vs pixel-MSE vs diagonal-Mahalanobis (±1 SD over seeds)")
    ax.legend(); fig.tight_layout()
    dpi = cfg._raw["figures"]["dpi"]
    for ext in ("pdf", "png"):
        fig.savefig(f"anomaly/outputs/figures/mahalanobis_bars.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _latex(res, P, q):
    mh = f"maha_q{q}"
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"type & intensity & LeWM latent & pixel-MSE & pixel-Maha \\", r"\midrule"]
    for t in P["types"]:
        for i in P["intensities"]:
            l, p, m = (_ms(res, "latent", t, i), _ms(res, "pixel_mse", t, i), _ms(res, mh, t, i))
            lines.append(f"{t} & {i} & {l[0]:.2f} $\\pm$ {l[1]:.2f} & {p[0]:.2f} $\\pm$ {p[1]:.2f} "
                         f"& {m[0]:.2f} $\\pm$ {m[1]:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path("anomaly/outputs/tables/mahalanobis_table.tex").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
