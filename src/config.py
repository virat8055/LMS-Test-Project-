"""Central configuration and reproducibility helpers.

Usage:
    from src.config import CFG, ROOT, set_seed, raw_data_path
    set_seed()
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "config" / "config.yaml", "r", encoding="ascii") as fh:
    CFG = yaml.safe_load(fh)

SEED: int = int(CFG["seed"])


def set_seed(seed: int = SEED) -> int:
    """Fix every random number generator the project uses."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # optional, only if torch is installed in later weeks
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    return seed


def path(key: str) -> Path:
    """Absolute path for an entry under `paths` in config.yaml."""
    p = ROOT / CFG["paths"][key]
    if p.suffix == "":
        p.mkdir(parents=True, exist_ok=True)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
    return p


def raw_data_path() -> Path:
    """First raw file that exists among the configured candidates."""
    for rel in CFG["paths"]["raw_candidates"]:
        p = ROOT / rel
        if p.exists():
            return p
    raise FileNotFoundError(
        "Raw ticket file not found. Copy it into data/raw/ (see README)."
    )
