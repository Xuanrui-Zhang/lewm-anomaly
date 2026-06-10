# Conformal Anomaly Detection on a Frozen LeWM Cube Model

A calibrated physical-anomaly detector built on a frozen, pretrained LeWM Cube
checkpoint. It scores a trajectory by the world model's per-step latent
prediction error, calibrates a threshold with split-conformal calibration, and
compares against two pixel baselines.

## Setup

```bash
uv venv --python 3.11
uv pip install -r requirements.txt
```

The checkpoint ships in the repo at `anomaly/checkpoints/`. All settings live in
`anomaly/config.yaml` (`checkpoint.device: cuda` auto-falls back to CPU).

## Replicate

**From the committed caches (CPU, ~1 min) — regenerate every figure and table:**

```bash
.venv/bin/python anomaly/scripts/03_calibrate_eval.py     # scores -> conformal -> AUROC
.venv/bin/python anomaly/scripts/04_make_figures.py       # figures + tables
.venv/bin/python anomaly/scripts/07_mahalanobis.py --figure-only
.venv/bin/python -m pytest anomaly/tests/
```

**Full rebuild (GPU + MuJoCo; downloads the OGBench dataset on first run):**

```bash
MUJOCO_GL=egl .venv/bin/python anomaly/scripts/01_cache_nominal.py
MUJOCO_GL=egl .venv/bin/python anomaly/scripts/02_cache_perturbed.py
.venv/bin/python anomaly/scripts/03_calibrate_eval.py
.venv/bin/python anomaly/scripts/04_make_figures.py
.venv/bin/python anomaly/scripts/07_mahalanobis.py
```

Outputs land in `anomaly/outputs/` (`figures/`, `tables/`).

---

Built on [LeWM](https://github.com/lucas-maes/le-wm) (MIT). See `LICENSE`.
