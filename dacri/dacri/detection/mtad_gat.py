"""MTAD-GAT: Multivariate Time-series Anomaly Detection via Graph Attention.

Lightweight reimplementation following Zhao et al. ICDM 2020 \\[8\\].
Uses two dot-product attention heads over KPIs and over time, followed by GRU
forecasting + reconstruction heads. Skips the original full GAT layer to keep
the code free of torch_geometric dependence; for paper-grade numbers this can
be swapped to the reference implementation."""
from __future__ import annotations

import numpy as np

from .base import AnomalyDetector

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as e:
    raise ImportError("MTADGATDetector requires torch") from e


class _AttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)

    def forward(self, x):
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        attn = torch.softmax(q @ k.transpose(-2, -1) / (x.shape[-1] ** 0.5), dim=-1)
        return attn @ v


class _MTADGAT(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32, window: int = 30):
        super().__init__()
        self.feature_attn = _AttentionBlock(window)   # over KPIs
        self.time_attn = _AttentionBlock(input_dim)   # over time
        self.gru = nn.GRU(input_dim * 3, hidden_dim, batch_first=True)
        self.recon_head = nn.Linear(hidden_dim, input_dim)
        self.fc_head = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        # x: [B, T, d]
        feat = self.feature_attn(x.transpose(1, 2)).transpose(1, 2)  # [B, T, d]
        timev = self.time_attn(x)                                    # [B, T, d]
        combined = torch.cat([x, feat, timev], dim=-1)               # [B, T, 3d]
        h, _ = self.gru(combined)
        recon = self.recon_head(h)
        forecast = self.fc_head(h[:, -1:, :])  # only last step's forecast
        return recon, forecast


def _windows(x: np.ndarray, w: int) -> np.ndarray:
    if x.shape[0] < w:
        raise ValueError(f"trajectory shorter than window: {x.shape[0]} < {w}")
    n = x.shape[0] - w + 1
    return np.stack([x[i : i + w] for i in range(n)], axis=0)


class MTADGATDetector(AnomalyDetector):
    name = "mtad_gat"

    def __init__(
        self,
        window: int = 30,
        hidden_dim: int = 32,
        lr: float = 1e-3,
        epochs: int = 20,
        batch_size: int = 64,
        gamma: float = 0.5,
        device: str | None = None,
        seed: int = 0,
    ) -> None:
        self.window = window
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.gamma = gamma
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self._model: _MTADGAT | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def _stdz(self, x: np.ndarray) -> np.ndarray:
        if self._mean is None or self._std is None:
            raise RuntimeError("fit() before standardization")
        if x.shape[1] != self._mean.shape[0]:
            raise ValueError(
                f"feature count mismatch: fitted {self._mean.shape[0]}, got {x.shape[1]}"
            )
        return (x - self._mean) / self._std

    def fit(self, x: np.ndarray, mask: np.ndarray | None = None) -> "MTADGATDetector":
        torch.manual_seed(self.seed)
        x = self._validate(x)
        self._mean = x.mean(axis=0)
        self._std = x.std(axis=0) + 1e-6
        x_n = self._stdz(x)

        wins = _windows(x_n, self.window)
        # targets: window itself (recon) + next-step (forecast)
        next_step = np.zeros((wins.shape[0], 1, x.shape[1]), dtype=float)
        for i in range(wins.shape[0]):
            j = i + self.window
            if j < x_n.shape[0]:
                next_step[i, 0] = x_n[j]
            else:
                next_step[i, 0] = wins[i, -1]

        loader = DataLoader(
            TensorDataset(
                torch.tensor(wins, dtype=torch.float32),
                torch.tensor(next_step, dtype=torch.float32),
            ),
            batch_size=self.batch_size,
            shuffle=True,
        )

        model = _MTADGAT(input_dim=x.shape[1], hidden_dim=self.hidden_dim, window=self.window).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        mse = nn.MSELoss()
        model.train()
        for _ in range(self.epochs):
            for win, nxt in loader:
                win = win.to(self.device)
                nxt = nxt.to(self.device)
                opt.zero_grad()
                recon, forecast = model(win)
                loss = self.gamma * mse(recon, win) + (1.0 - self.gamma) * mse(forecast, nxt)
                loss.backward()
                opt.step()
        self._model = model.eval()
        return self

    def score(self, x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("fit() before score()")
        x = self._validate(x)
        x_n = self._stdz(x)
        T = x_n.shape[0]

        wins = _windows(x_n, self.window)
        with torch.no_grad():
            xt = torch.tensor(wins, dtype=torch.float32, device=self.device)
            recon, _ = self._model(xt)
            recon = recon.cpu().numpy()
        err = ((wins - recon) ** 2).mean(axis=2)  # [n_windows, window]

        scores = np.zeros(T, dtype=float)
        counts = np.zeros(T, dtype=int)
        for i in range(err.shape[0]):
            scores[i : i + self.window] += err[i]
            counts[i : i + self.window] += 1
        scores = np.where(counts > 0, scores / np.maximum(counts, 1), 0.0)
        scores[: self.window - 1] = scores[self.window - 1]
        return scores
