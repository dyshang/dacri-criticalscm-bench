"""Episode-level train/val/test splitting (§8.1)."""
from __future__ import annotations

from typing import Sequence, TypeVar

import numpy as np

T = TypeVar("T")


def split_episodes(
    episodes: Sequence[T],
    train: float = 0.6,
    val: float = 0.2,
    test: float = 0.2,
    seed: int = 0,
) -> tuple[list[T], list[T], list[T]]:
    """Shuffle then partition into train/val/test by fractional sizes."""
    if not abs(train + val + test - 1.0) < 1e-6:
        raise ValueError(f"split fractions must sum to 1, got {train + val + test}")
    n = len(episodes)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(round(n * train))
    n_val = int(round(n * val))
    tr = [episodes[i] for i in idx[:n_train]]
    va = [episodes[i] for i in idx[n_train : n_train + n_val]]
    te = [episodes[i] for i in idx[n_train + n_val :]]
    return tr, va, te
