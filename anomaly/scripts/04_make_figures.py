"""Steps 8-9 — slide-ready figures + report artifacts.

Figures (300 DPI, pdf + png):
  auroc_bar_chart        headline: local latent vs local pixel AUROC, per cell
  global_vs_local        the locality finding: global (~0.5) vs local latent AUROC
  calibration_diagram    empirical Type-I rate vs target alpha, per score function
Tables:
  headline_table.tex, calibration_table.tex
And outputs/README.md (auto summary).

Usage: python anomaly/scripts/04_make_figures.py
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from anomaly.src.utils import load_config

FIG = Path("anomaly/outputs/figures")
TAB = Path("anomaly/outputs/tables")
TEAL, ORANGE = "#1b9e9e", "#e6820a"


def _cells(P):
    return [(t, i) for t in P["types"] for i in P["intensities"]]


def _agg(res, sf):
    """Return {(type,intensity): (mean_auroc, std_auroc)} over seeds for a score func."""
    sub = res[res.score_function == sf]
    out = {}
    for (t, i), g in sub.groupby(["perturbation_type", "intensity"]):
        out[(t, i)] = (g.auroc.mean(), g.auroc.std(ddof=0))
    return out


def _save(fig, name, dpi):
    fig.savefig(FIG / f"{name}.pdf", dpi=dpi, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def headline_chart(res, P, dpi):
    cells = _cells(P)
    lat, pix = _agg(res, "latent_local"), _agg(res, "pixel_local")
    labels = [f"{t}\n{i}" for t, i in cells]
    x = np.arange(len(cells)); w = 0.4
    lm = [lat[c][0] for c in cells]; ls = [lat[c][1] for c in cells]
    pm = [pix[c][0] for c in cells]; ps = [pix[c][1] for c in cells]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w / 2, lm, w, yerr=ls, capsize=3, label="latent (local)", color=TEAL)
    ax.bar(x + w / 2, pm, w, yerr=ps, capsize=3, label="pixel (local)", color=ORANGE)
    ax.axhline(0.5, ls="--", color="k", lw=1, label="random")
    best = int(np.argmax(lm))
    ax.annotate(f"{lm[best]:.2f}", (x[best] - w / 2, lm[best]),
                textcoords="offset points", xytext=(0, 4), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("AUROC"); ax.set_ylim(0.4, 1.0)
    ax.set_title("Local VoE detection: latent vs pixel (±1 SD over seeds)")
    ax.legend(); fig.tight_layout()
    _save(fig, "auroc_bar_chart", dpi)


def global_vs_local(res, P, dpi):
    cells = _cells(P)
    g, l = _agg(res, "latent_global"), _agg(res, "latent_local")
    labels = [f"{t}\n{i}" for t, i in cells]
    x = np.arange(len(cells)); w = 0.4
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w / 2, [g[c][0] for c in cells], w, yerr=[g[c][1] for c in cells],
           capsize=3, label="latent (global max)", color="#888888")
    ax.bar(x + w / 2, [l[c][0] for c in cells], w, yerr=[l[c][1] for c in cells],
           capsize=3, label="latent (local window)", color=TEAL)
    ax.axhline(0.5, ls="--", color="k", lw=1, label="random")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("AUROC"); ax.set_ylim(0.3, 1.0)
    ax.set_title("VoE surprise is transient: global aggregation ~0.5, local recovers it")
    ax.legend(); fig.tight_layout()
    _save(fig, "global_vs_local", dpi)


def calibration_diagram(res, alpha, dpi):
    funcs = ["latent_local", "pixel_local", "latent_global", "pixel_global"]
    ea = [res[res.score_function == sf].empirical_alpha.iloc[0] for sf in funcs]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(funcs, ea, color=[TEAL, ORANGE, "#6fb7b7", "#f0b366"])
    ax.axhline(alpha, ls="--", color="k", label=f"target α = {alpha}")
    for b, v in zip(bars, ea):
        ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9)
    ax.set_ylabel("empirical Type-I rate"); ax.set_title("Conformal calibration: empirical α vs target")
    ax.legend(); plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout(); _save(fig, "calibration_diagram", dpi)


def latex_tables(res, P, alpha):
    cells = _cells(P)
    lat, pix = _agg(res, "latent_local"), _agg(res, "pixel_local")
    lines = [r"\begin{tabular}{llcc}", r"\toprule",
             r"type & intensity & latent (local) & pixel (local) \\", r"\midrule"]
    for t, i in cells:
        lines.append(f"{t} & {i} & {lat[(t,i)][0]:.2f} $\\pm$ {lat[(t,i)][1]:.2f} "
                     f"& {pix[(t,i)][0]:.2f} $\\pm$ {pix[(t,i)][1]:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "headline_table.tex").write_text("\n".join(lines))

    funcs = ["latent_local", "pixel_local", "latent_global", "pixel_global"]
    cl = [r"\begin{tabular}{lcc}", r"\toprule",
          r"score function & empirical $\alpha$ & target $\alpha$ \\", r"\midrule"]
    for sf in funcs:
        e = res[res.score_function == sf].empirical_alpha.iloc[0]
        cl.append(f"{sf.replace('_',' ')} & {e:.3f} & {alpha:.2f} \\\\")
    cl += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "calibration_table.tex").write_text("\n".join(cl))


def write_summary(res, P, alpha, cfg):
    lat = _agg(res, "latent_local"); pix = _agg(res, "pixel_local")
    glob = _agg(res, "latent_global")
    phys = [lat[("physical", i)][0] for i in P["intensities"]]
    best = max(lat.items(), key=lambda kv: kv[1][0])
    n_cal = cfg._raw["data"]["num_calibration"]; n_test = cfg._raw["data"]["num_test_nominal"]
    txt = f"""# Anomaly-detection run summary

- Frozen checkpoint: `{cfg._raw['checkpoint']['path']}`
- Nominal: {n_cal} calibration + {n_test} test; perturbed: {len(P['types'])}×{len(P['intensities'])}×{len(P['seeds'])} cells × {cfg._raw['data']['num_test_perturbed']}.
- Conformal target α = {alpha}; local window = {cfg._raw['eval']['local_window']} steps.

## Headline (local detector, AUROC, mean over seeds)
- Best cell: **{best[0][0]}-{best[0][1]} = {best[1][0]:.2f}** (latent, local).
- Physical (low/med/high): {phys[0]:.2f} / {phys[1]:.2f} / {phys[2]:.2f}.
- Global-max latent AUROC averages ~{np.mean([v[0] for v in glob.values()]):.2f} → the VoE
  surprise is transient; only the local window recovers it.

## Empirical calibration (Type-I rate, target {alpha})
""" + "\n".join(
        f"- {sf}: {res[res.score_function==sf].empirical_alpha.iloc[0]:.3f}"
        for sf in ["latent_local", "pixel_local", "latent_global", "pixel_global"]) + """

## Figures
- `figures/auroc_bar_chart.{pdf,png}` — headline local latent vs pixel.
- `figures/global_vs_local.{pdf,png}` — locality finding.
- `figures/calibration_diagram.{pdf,png}` — empirical α vs target.
- `figures/score_distributions.png` — score histograms.
"""
    Path("anomaly/outputs/README.md").write_text(txt)


def main():
    cfg = load_config()
    P = cfg._raw["perturbations"]; alpha = cfg._raw["calibration"]["alpha"]
    dpi = cfg._raw["figures"]["dpi"]
    res = pd.read_csv("anomaly/outputs/tables/results.csv")
    FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    headline_chart(res, P, dpi)
    global_vs_local(res, P, dpi)
    calibration_diagram(res, alpha, dpi)
    latex_tables(res, P, alpha)
    write_summary(res, P, alpha, cfg)
    print("[04] figures + tables + outputs/README.md written")


if __name__ == "__main__":
    main()
