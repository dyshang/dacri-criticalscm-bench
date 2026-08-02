"""Deterministic seeding for reproducibility."""
from __future__ import annotations

import hashlib
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed numpy, Python random, and torch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def derive_seed(base_seed: int, label: str) -> int:
    """Deterministically derive a sub-seed for a named pipeline component."""
    h = hashlib.sha256(f"{base_seed}::{label}".encode()).digest()
    return int.from_bytes(h[:4], "big")
