"""Frozen LeWM checkpoint loader + score interface.

Wraps a pretrained, frozen LeWM Cube checkpoint and exposes the two operations
the detector needs:

    encode(observations)        -> per-frame latents
    predict_next(latents, acts) -> one-step (teacher-forced) latent predictions

Nothing here is trained. The checkpoint is a full module pickle; we call its own
``encode``/``predict``. The predictor is causal with a position embedding of
length ``history_window`` (H), so ``predict_next`` slides an H-length window and
reads the last position as the prediction of the next latent.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

# Repo root = parent of the anomaly/ directory (this file is anomaly/src/...).
_REPO_ROOT = Path(__file__).resolve().parents[2]

# ImageNet normalization — matches stable_pretraining's dataset_stats.ImageNet,
# i.e. the preprocessing the frozen encoder was trained with.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resolve_path(path: str | Path) -> Path:
    """Resolve a possibly-relative path against the LeWM repo root."""
    p = Path(path)
    return p if p.is_absolute() else (_REPO_ROOT / p)


class FrozenLeWM:
    """Frozen LeWM Cube world model: encoder phi_theta + predictor f_phi."""

    def __init__(self, checkpoint_path: str | Path, device: str = "cuda"):
        ckpt = resolve_path(checkpoint_path)
        if not ckpt.exists():
            raise FileNotFoundError(f"checkpoint not found: {ckpt}")

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        model = torch.load(ckpt, weights_only=False, map_location="cpu")
        model = model.to(self.device).eval()
        for p in model.parameters():
            p.requires_grad = False
        self.model = model

        # Infer the model contract from the loaded weights.
        # Predictor position embedding length == causal history window H.
        self.history_window: int = int(self.model.predictor.pos_embedding.shape[1])
        # Action encoder input channels == effective (frameskip-stacked) action dim.
        self.action_dim: int = int(self.model.action_encoder.patch_embed.in_channels)

        mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 1, 3, 1, 1)
        self._img_mean, self._img_std = mean, std

        # Cache the latent dim with a tiny dummy encode.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 3, 224, 224, device=self.device)
            self.latent_dim: int = int(self.encode(dummy, preprocess=False).shape[-1])

    # ------------------------------------------------------------------ #
    # preprocessing
    # ------------------------------------------------------------------ #
    def preprocess_pixels(self, observations: Tensor) -> Tensor:
        """uint8/float pixels -> ImageNet-normalized float, on the model device.

        Accepts (B, T, C, H, W) with values either in [0, 255] (uint8) or
        already in [0, 1]. Returns float32 (B, T, C, H, W) normalized.
        """
        x = observations.to(self.device).float()
        if x.max() > 1.5:  # heuristically uint8 in [0, 255]
            x = x / 255.0
        return (x - self._img_mean) / self._img_std

    # ------------------------------------------------------------------ #
    # core interface
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def encode(self, observations: Tensor, preprocess: bool = True) -> Tensor:
        """observations: (B, T, C, H, W) -> latents: (B, T, D).

        If ``preprocess`` is True the pixels are ImageNet-normalized first.
        """
        x = self.preprocess_pixels(observations) if preprocess else observations.to(self.device)
        out = self.model.encode({"pixels": x})
        return out["emb"]  # (B, T, D)

    @torch.no_grad()
    def predict_next(self, latents: Tensor, actions: Tensor) -> Tensor:
        """latents: (B, T, D), actions: (B, T, A) -> next latents: (B, T-1, D).

        Teacher-forced one-step prediction: output[:, t] is the prediction of
        latents[:, t+1] given the (causal, length<=H) history of latents and
        actions up to and including index t.
        """
        latents = latents.to(self.device)
        actions = actions.to(self.device).float()
        B, T, D = latents.shape
        H = self.history_window

        act_emb = self.model.action_encoder(actions)  # (B, T, A_emb)

        preds = []
        for t in range(T - 1):
            lo = max(0, t - H + 1)
            ctx_z = latents[:, lo : t + 1]      # (B, w<=H, D)
            ctx_a = act_emb[:, lo : t + 1]      # (B, w<=H, A_emb)
            out = self.model.predict(ctx_z, ctx_a)  # (B, w, D)
            preds.append(out[:, -1])            # prediction of latents[:, t+1]
        return torch.stack(preds, dim=1)        # (B, T-1, D)
