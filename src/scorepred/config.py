"""Configuration loading and path resolution.

All paths are resolved relative to the repository root so the project runs
on any machine. ``SCOREPRED_DATA_DIR`` may point the data folder elsewhere.
"""
from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


@lru_cache(maxsize=1)
def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get_path(key: str, create: bool = True) -> Path:
    """Return an absolute path for a key under ``paths`` in the config."""
    cfg = load_config()
    if key == "data_dir" and os.environ.get("SCOREPRED_DATA_DIR"):
        p = Path(os.environ["SCOREPRED_DATA_DIR"])
    else:
        p = PROJECT_ROOT / cfg["paths"][key]
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def raw_csv_path() -> Path:
    cfg = load_config()
    return get_path("data_dir") / "raw" / cfg["dataset"]["raw_filename"]


def processed_path() -> Path:
    cfg = load_config()
    d = get_path("data_dir") / "processed"
    d.mkdir(parents=True, exist_ok=True)
    return d / cfg["dataset"]["processed_filename"]


def set_seed(seed: int | None = None) -> int:
    """Fix Python/NumPy (and torch, if installed) random seeds."""
    seed = load_config()["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass
    return seed
