"""Deployment cost profile — per-frame detection latency on CPU/GPU.

The online detector costs one ViT-tiny encode + one 1-step predictor call per
frame; the conformal check is a single comparison (free). This measures it so the
"runs in real-time on CPU, no GPU needed" claim is backed by a reproducible number.

Usage:
  python anomaly/scripts/06_benchmark.py                 # default torch threads
  OMP_NUM_THREADS=1 python anomaly/scripts/06_benchmark.py --threads 1   # single core
  python anomaly/scripts/06_benchmark.py --device cuda
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from anomaly.src.model_wrapper import FrozenLeWM
from anomaly.src.scores import latent_score_per_step
from anomaly.src.utils import load_config


def _bench(fn, n):
    for _ in range(3):  # warmup
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t) / n * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    cfg = load_config()
    m = FrozenLeWM(cfg.checkpoint.path, device=args.device)
    T = cfg._raw["eval"]["trajectory_length"]
    dev = m.device.type
    print(f"device={dev}  torch_threads={torch.get_num_threads()}  "
          f"D={m.latent_dim}  H={m.history_window}")

    obs1 = torch.randint(0, 256, (1, 1, 3, 224, 224), dtype=torch.uint8)
    ctxz = torch.randn(1, m.history_window, m.latent_dim)
    ctxa = torch.randn(1, m.history_window, m.action_dim)
    enc = _bench(lambda: m.encode(obs1), args.iters)
    pred = _bench(lambda: m.predict_next(ctxz, ctxa), args.iters)
    per_frame = enc + pred

    obs = torch.randint(0, 256, (T + 1, 3, 224, 224), dtype=torch.uint8)
    act = torch.randn(T, m.action_dim)
    traj = _bench(lambda: latent_score_per_step(obs, act, m), 5)

    # pixel baselines (per-frame): inter-frame MSE and diagonal-Mahalanobis
    fa = torch.randint(0, 256, (3, 224, 224), dtype=torch.uint8).float()
    fb = torch.randint(0, 256, (3, 224, 224), dtype=torch.uint8).float()
    var = torch.rand(3, 224, 224) * 100 + 1.0  # precomputed per-pixel variance (+floor)
    mse = _bench(lambda: ((fb - fa) ** 2).mean(), 2000)
    maha = _bench(lambda: (((fb - fa) ** 2) / var).mean(), 2000)

    print(f"\n-- LeWM latent --")
    print(f"per-frame encode:     {enc:8.2f} ms")
    print(f"1-step predict:       {pred:8.2f} ms")
    print(f"per-frame detection:  {per_frame:8.2f} ms  (~{1000 / per_frame:.1f} FPS)")
    print(f"full {T + 1}-frame score:  {traj:8.0f} ms")
    print(f"-- pixel baselines (per frame) --")
    print(f"pixel MSE:            {mse:8.3f} ms  (~{1000 / mse:.0f} FPS)")
    print(f"pixel Mahalanobis:    {maha:8.3f} ms  (~{1000 / maha:.0f} FPS)")
    print(f"latent / pixel-MSE cost ratio: {per_frame / mse:.0f}x")


if __name__ == "__main__":
    main()
