"""Anomaly detectors with one interface: ``fit(windows)`` and ``score(windows)`` (ADR 017).

Both take windows of shape (N, W, F) and return one raw anomaly score per window, where a
larger score is more anomalous. Torch is imported only inside the autoencoder, so the
Isolation Forest path runs without the optional ``dl`` extra.
"""

import importlib.util
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import IsolationForest

from aeropredict.anomaly.features import flatten_windows, window_summary

SEED = 42
ISOLATION_FOREST = "isolation_forest"
AUTOENCODER = "autoencoder"


class Detector(Protocol):
    """The shared detector interface."""

    name: str

    def fit(self, windows: NDArray[np.floating]) -> "Detector":
        """Fit on windows (N, W, F) and return the detector."""
        ...

    def score(self, windows: NDArray[np.floating]) -> NDArray[np.float64]:
        """Return one raw anomaly score per window (larger = more anomalous)."""
        ...


class IsolationForestDetector:
    """Isolation Forest on per-window summaries (last, mean, slope, std of every sensor)."""

    name = ISOLATION_FOREST

    def __init__(
        self, n_estimators: int = 200, contamination: str | float = "auto", seed: int = SEED
    ) -> None:
        self.model = IsolationForest(
            n_estimators=n_estimators, contamination=contamination, random_state=seed
        )

    def fit(self, windows: NDArray[np.floating]) -> "IsolationForestDetector":
        """Fit the forest on the window summaries."""
        self.model.fit(window_summary(windows))
        return self

    def score(self, windows: NDArray[np.floating]) -> NDArray[np.float64]:
        """Return ``-score_samples``: larger means easier to isolate, so more anomalous."""
        return -self.model.score_samples(window_summary(windows))


class AutoencoderDetector:
    """MLP autoencoder on flattened windows; the score is the mean squared reconstruction error.

    The network is ``input -> 64 -> 8 -> 64 -> input`` with ReLU between layers and a linear
    output, trained with MSE and AdamW for a fixed number of epochs and no early stopping.
    """

    name = AUTOENCODER

    def __init__(
        self,
        hidden: int = 64,
        bottleneck: int = 8,
        epochs: int = 30,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = SEED,
        num_threads: int = 0,
    ) -> None:
        self.hidden, self.bottleneck = hidden, bottleneck
        self.epochs, self.batch_size = epochs, batch_size
        self.learning_rate, self.weight_decay = learning_rate, weight_decay
        self.seed, self.num_threads = seed, num_threads
        self.fit_seconds_: float | None = None
        self.losses_: list[float] = []

    def fit(self, windows: NDArray[np.floating]) -> "AutoencoderDetector":
        """Train the autoencoder on the given windows."""
        import time

        import torch
        from torch import nn

        from aeropredict.deep.training import seed_everything

        started = time.perf_counter()
        seed_everything(self.seed, self.num_threads)
        data = torch.from_numpy(flatten_windows(windows))
        width = data.shape[1]
        self.network_ = nn.Sequential(
            nn.Linear(width, self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, self.bottleneck),
            nn.ReLU(),
            nn.Linear(self.bottleneck, self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, width),
        )
        optimizer = torch.optim.AdamW(
            self.network_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        loss_function = nn.MSELoss()
        generator = torch.Generator().manual_seed(self.seed)
        self.losses_ = []
        self.network_.train()
        for _ in range(self.epochs):
            order = torch.randperm(len(data), generator=generator)
            total = 0.0
            for begin in range(0, len(data), self.batch_size):
                batch = data[order[begin : begin + self.batch_size]]
                optimizer.zero_grad()
                loss = loss_function(self.network_(batch), batch)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            self.losses_.append(total / len(data))
        self.network_.eval()
        self.fit_seconds_ = time.perf_counter() - started
        return self

    def score(self, windows: NDArray[np.floating]) -> NDArray[np.float64]:
        """Return the mean squared reconstruction error of every window."""
        import torch

        if not hasattr(self, "network_"):
            raise ValueError("AutoencoderDetector must be fitted first")
        data = torch.from_numpy(flatten_windows(windows))
        with torch.no_grad():
            error = ((self.network_(data) - data) ** 2).mean(dim=1)
        return error.numpy().astype(np.float64)


def torch_available() -> bool:
    """Return True when the optional torch dependency can be imported."""
    try:
        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


def make_detector(name: str, num_threads: int = 0) -> Detector:
    """Build a detector with the settings fixed in ADR 017."""
    if name == ISOLATION_FOREST:
        return IsolationForestDetector()
    if name == AUTOENCODER:
        return AutoencoderDetector(num_threads=num_threads)
    raise ValueError(f"Unknown detector {name!r}; expected {ISOLATION_FOREST} or {AUTOENCODER}")


def available_detectors() -> tuple[str, ...]:
    """Detectors that can run here: the autoencoder needs torch."""
    return (ISOLATION_FOREST, AUTOENCODER) if torch_available() else (ISOLATION_FOREST,)
