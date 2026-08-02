"""LSTM autoencoder detector — sequence-to-sequence reconstruction error."""
from __future__ import annotations

import numpy as np

from .base import AnomalyDetector

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as e:
    raise ImportError("LSTMAutoencoderDetector requires torch") from e


class _LSTMAE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.decoder = nn.LSTM(hidden_dim, input_dim, batch_first=True)

    def forward(self, x):
        h, _ = self.encoder(x)
        recon, _ = self.decoder(h)
        return recon


def _windows(x: np.ndarray, w: int) -> np.ndarray:
    """Return overlapping windows of shape [n_windows, w, d]."""
    if x.shape[0] < w:
        raise ValueError(f"trajectory shorter than window: {x.shape[0]} < {w}")
    n = x.shape[0] - w + 1
    return np.stack([x[i : i + w] for i in range(n)], axis=0)


class LSTMAutoencoderDetector(AnomalyDetector):
    name = "lstm_ae"

    def __init__(
        self,
        window: int = 30,
        hidden_dim: int = 32,
        lr: float = 1e-3,
        epochs: int = 20,
        batch_size: int = 64,
        device: str | None = None,
        seed: int = 0,
    ) -> None:
        self.window = window
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self._model: _LSTMAE | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        if self._mean is None or self._std is None:
            raise RuntimeError("fit before standardize")
        if x.shape[1] != self._mean.shape[0]:
            raise ValueError(
                f"feature count mismatch: fitted {self._mean.shape[0]}, got {x.shape[1]}"
            )
        return (x - self._mean) / self._std

    def fit(self, x: np.ndarray, mask: np.ndarray | None = None) -> "LSTMAutoencoderDetector":
        torch.manual_seed(self.seed)
        x = self._validate(x)
        self._mean = x.mean(axis=0)
        self._std = x.std(axis=0) + 1e-6
        x_n = self._standardize(x)

        windows = _windows(x_n, self.window)
        dataset = TensorDataset(torch.tensor(windows, dtype=torch.float32))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        model = _LSTMAE(input_dim=x.shape[1], hidden_dim=self.hidden_dim).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        model.train()
        for _ in range(self.epochs):
            for (batch,) in loader:
                batch = batch.to(self.device)
                opt.zero_grad()
                recon = model(batch)
                loss = loss_fn(recon, batch)
                loss.backward()
                opt.step()
        self._model = model.eval()
        return self

    def score(self, x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("fit() before score()")
        x = self._validate(x)
        x_n = self._standardize(x)
        T = x_n.shape[0]
        scores = np.full(T, np.nan, dtype=float)
        counts = np.zeros(T, dtype=int)
        sums = np.zeros(T, dtype=float)

        windows = _windows(x_n, self.window)
        with torch.no_grad():
            xt = torch.tensor(windows, dtype=torch.float32, device=self.device)
            recon = self._model(xt).cpu().numpy()
        err = ((windows - recon) ** 2).mean(axis=2)  # [n_windows, window]

        for i in range(err.shape[0]):
            sums[i : i + self.window] += err[i]
            counts[i : i + self.window] += 1
        scores = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
        scores[:self.window - 1] = scores[self.window - 1]  # backfill
        return scores
