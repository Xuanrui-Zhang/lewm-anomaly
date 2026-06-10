"""Render before/after frame strips for each intervention (visual / physical / gravity).

Shows where each intervention is applied and that it persists for the rest of the
clip. Saves one PNG strip per intervention.

Usage: python anomaly/scripts/08_intervention_strips.py
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from anomaly.src.rollout import EpisodeSource, make_env, rollout_trajectory
from anomaly.src.utils import load_config

# (type, intensity, episode, injection_t, title)
# Inject early (t=2) while the cube rests free on the table, so each intervention is
# shown on the same resting cube (the cube is grasped/lifted by ~t=4).
SPECS = [
    ("visual", "high", 2000, 2, "Visual intervention — recolor cube (Δcolor 0.50)"),
    ("physical", "med", 2000, 2, "Physical intervention — teleport cube (15 cm)"),
    ("gravity", "med", 2000, 2, "Gravity intervention — reverse gravity (cube falls up)"),
]


def strip(env, src, cfg, ptype, inten, ep, inj, title):
    E, P = cfg._raw["eval"], cfg._raw["perturbations"]
    T, fs = E["trajectory_length"], E["frameskip"]
    tr = rollout_trajectory(env, src.get(ep), T, fs, ptype, inten, inj, P, seed=ep)
    obs = tr["observations"].permute(0, 2, 3, 1).numpy()  # (T+1, H, W, C) uint8
    obs = obs[:, 30:210, 22:202, :]  # light center crop (zoom in on the workspace)

    idxs = sorted(set(int(np.clip(v, 0, T)) for v in
                      [inj - 2, inj - 1, inj, inj + 1, inj + 2, inj + 3, inj + 6, T]))
    fig, axes = plt.subplots(1, len(idxs), figsize=(3.0 * len(idxs), 3.4))
    for ax, ix in zip(axes, idxs):
        ax.imshow(obs[ix]); ax.set_xticks([]); ax.set_yticks([])
        post = ix > inj
        tag = ""
        if ix == inj:
            tag = "\nlast normal"
        elif ix == inj + 1:
            tag = "\n← intervention"
        elif ix == T:
            tag = "\nfinal frame"
        ax.set_title(f"t={ix}{tag}", fontsize=9, color=("red" if post else "black"))
        for sp in ax.spines.values():
            sp.set_color("red" if post else "0.55")
            sp.set_linewidth(3 if post else 1)
    fig.suptitle(title + "   —   red = post-intervention (change persists, does not revert)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = Path(f"anomaly/outputs/figures/intervention_{ptype}.png")
    fig.savefig(out, dpi=160, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main():
    cfg = load_config()
    env = make_env(cfg._raw["eval"]["img_size"])
    src = EpisodeSource(cfg._raw["data"]["dataset_name"], cache_dir="data")
    for ptype, inten, ep, inj, title in SPECS:
        strip(env, src, cfg, ptype, inten, ep, inj, title)


if __name__ == "__main__":
    main()
