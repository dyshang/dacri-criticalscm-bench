"""USAD: UnSupervised Anomaly Detection (Audibert et al., KDD 2020)."""
from __future__ import annotations

import numpy as np

from .base import AnomalyDetector

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as e:
    raise ImportError("USADDetector requires torch") from e


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


class _USAD(nn.Module):
    def __init__(self, flat_dim: int, latent_dim: int = 16):
        super().__init__()
        self.E = _mlp(flat_dim, flat_dim // 2, latent_dim)
        self.D1 = _mlp(latent_dim, flat_dim // 2, flat_dim)
        self.D2 = _mlp(latent_dim, flat_dim // 2, flat_dim)

    def reconstruct(self, x):
        z = self.E(x)
        x1 = self.D1(z)
        x2 = self.D2(z)
        x_d1d2 = self.D1(self.E(x2))
        return x1, x2, x_d1d2


def _windows(x: np.ndarray, w: int) -> np.ndarray:
    if x.shape[0] < w:
        raise ValueError(f"trajectory shorter than window: {x.shape[0]} < {w}")
    n = x.shape[0] - w + 1
    return np.stack([x[i : i + w] for i in range(n)], axis=0)


class USADDetector(AnomalyDetector):
    name = "usad"

    def __init__(
        self,
        window: int = 30,
        latent_dim: int = 16,
        lr: float = 1e-3,
        epochs: int = 20,
        batch_size: int = 64,
        alpha: float = 0.5,
        device: str | None = None,
        seed: int = 0,
    ) -> None:
        self.window = window
        self.latent_dim = latent_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.alpha = alpha
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self._model: _USAD | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._dim: int | None = None

    def _stdz(self, x: np.ndarray) -> np.ndarray:
        if self._mean is None or self._std is None:
            raise RuntimeError("fit() before standardization")
        if x.shape[1] != self._mean.shape[0]:
            raise ValueError(
                f"feature count mismatch: fitted {self._mean.shape[0]}, got {x.shape[1]}"
            )
        return (x - self._mean) / self._std

    def fit(self, x: np.ndarray, mask: np.ndarray | None = None) -> "USADDetector":
        torch.manual_seed(self.seed)
        x = self._validate(x)
        self._dim = x.shape[1]
        self._mean = x.mean(axis=0)
        self._std = x.std(axis=0) + 1e-6
        x_n = self._stdz(x)
        flat_dim = self.window * x.shape[1]

        wins = _windows(x_n, self.window).reshape(-1, flat_dim)
        loader = DataLoader(
            TensorDataset(torch.tensor(wins, dtype=torch.float32)),
            batch_size=self.batch_size,
            shuffle=True,
        )

        model = _USAD(flat_dim, latent_dim=self.latent_dim).to(self.device)
        opt1 = torch.optim.Adam(list(model.E.parameters()) + list(model.D1.parameters()), lr=self.lr)
        opt2 = torch.optim.Adam(list(model.E.parameters()) + list(model.D2.parameters()), lr=self.lr)
        mse = nn.MSELoss()
        model.train()
        for epoch in range(1, self.epochs + 1):
            n = epoch
            for (batch,) in loader:
                batch = batch.to(self.device)
                # phase 1: D1 minimizes ||x - D1(E(x))||² + (1/n) ||x - D1(E(D2(E(x))))||²
                x1, x2, x_d1d2 = model.reconstruct(batch)
                loss1 = (1.0 / n) * mse(x_d1d2, batch) + (1.0 - 1.0 / n) * mse(x1, batch)
                opt1.zero_grad()
                loss1.backward(retain_graph=True)
                opt1.step()
                # phase 2: D2 maximizes ||x - D1(E(D2(E(x))))||²
                x1, x2, x_d1d2 = model.reconstruct(batch)
                loss2 = (1.0 - 1.0 / n) * mse(x2, batch) - (1.0 / n) * mse(x_d1d2, batch)
                opt2.zero_grad()
                loss2.backward()
                opt2.step()
        self._model = model.eval()
        return self

    def score(self, x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("fit() before score()")
        x = self._validate(x)
        x_n = self._stdz(x)
        T = x_n.shape[0]
        flat_dim = self.window * x.shape[1]

        wins = _windows(x_n, self.window).reshape(-1, flat_dim)
        with torch.no_grad():
            xt = torch.tensor(wins, dtype=torch.float32, device=self.device)
            x1, x2, x_d1d2 = self._model.reconstruct(xt)
            score_a = ((xt - x1) ** 2).mean(dim=1).cpu().numpy()
            score_b = ((xt - x_d1d2) ** 2).mean(dim=1).cpu().numpy()
        window_score = self.alpha * score_a + (1.0 - self.alpha) * score_b

        # Assign each window's score to the last timestep of that window.
        # Timesteps in the warmup period [0, window-2] are backfilled from
        # the first computed score, matching the LSTM-AE convention.
        scores = np.zeros(T, dtype=float)
        for i, s in enumerate(window_score):
            scores[i + self.window - 1] = s
        scores[: self.window - 1] = scores[self.window - 1]
        return scores
