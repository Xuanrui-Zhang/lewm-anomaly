"""Ablation — local-detector AUROC vs window size k (uses cached per-step stats).

Usage: python anomaly/scripts/05_window_sweep.py
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from anomaly.src.metrics import auroc
from anomaly.src.scores import local_window_score
from anomaly.src.utils import load_config

KS = [1, 2, 3, 4, 5, 8]


def _col(ps, ref, k):
    return np.array([local_window_score(ps[i], int(ref[i]), k) for i in range(len(ps))])


def main():
    cfg = load_config()
    P = cfg._raw["perturbations"]
    cache = Path(cfg._raw["data"]["cache_dir"])
    nom = np.load(cache / "nominal" / "nominal.npz", allow_pickle=True)
    m = nom["split"] == "test"
    nom_lat = {k: _col(nom["latent_ps"][m], nom["ref_t"][m], k) for k in KS}

    fig, ax = plt.subplots(figsize=(8, 5))
    for ptype in P["types"]:
        for inten in P["intensities"]:
            curve = []
            for k in KS:
                aus = []
                for seed in P["seeds"]:
                    d = np.load(cache / "perturbed" / ptype / inten / f"seed{seed}" / "scores.npz")
                    aus.append(auroc(_col(d["latent_ps"], d["ref_t"], k), nom_lat[k]))
                curve.append(np.mean(aus))
            ls = {"physical": "-", "gravity": "--", "visual": ":"}[ptype]
            ax.plot(KS, curve, ls, marker="o", label=f"{ptype}-{inten}")
    ax.axhline(0.5, color="k", lw=1, ls="--", alpha=0.5)
    ax.set_xlabel("local window size k (model-steps)")
    ax.set_ylabel("latent AUROC (mean over seeds)")
    ax.set_title("VoE is a single-step transient: AUROC peaks at k=1")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    out = Path("anomaly/outputs/figures/window_sweep")
    dpi = cfg._raw["figures"]["dpi"]
    fig.savefig(f"{out}.pdf", dpi=dpi, bbox_inches="tight")
    fig.savefig(f"{out}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("[05] wrote outputs/figures/window_sweep.{pdf,png}")


if __name__ == "__main__":
    main()
