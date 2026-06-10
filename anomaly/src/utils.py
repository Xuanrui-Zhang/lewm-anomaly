"""Shared helpers: config loading, logging, RNG, path resolution."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

_ANOMALY_DIR = Path(__file__).resolve().parents[1]   # .../anomaly
_REPO_ROOT = Path(__file__).resolve().parents[2]      # LeWM repo root
DEFAULT_CONFIG = _ANOMALY_DIR / "config.yaml"


def _to_ns(obj):
    """Recursively turn dicts into attribute-accessible namespaces (dict access kept)."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_ns(v) for v in obj]
    return obj


def load_config(path: str | Path | None = None) -> SimpleNamespace:
    """Load anomaly/config.yaml as a nested namespace."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as f:
        raw = yaml.safe_load(f)
    cfg = _to_ns(raw)
    cfg._raw = raw  # keep the plain dict around too
    return cfg


def resolve_repo_path(path: str | Path) -> Path:
    """Resolve a path relative to the LeWM repo root."""
    p = Path(path)
    return p if p.is_absolute() else (_REPO_ROOT / p)


def setup_logging(log_file: str | Path | None = None) -> logging.Logger:
    """Log to both stdout and an optional file (reproducible/auditable runs)."""
    logger = logging.getLogger("anomaly")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def set_seed(seed: int) -> None:
    """Seed numpy + torch for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
