"""Shared training loop and a sklearn-style regressor for windowed deep models.

This is the only module (with ``models``) that imports torch. Install the ``dl`` extra.
"""

import copy
import logging
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import nn

from aeropredict.config import TrainingConfig
from aeropredict.deep.models import make_network
from aeropredict.deep.windows import WindowBuilder, split_early_stopping_engines

LOGGER = logging.getLogger(__name__)
TARGET_COLUMN = "rul_piecewise"


def seed_everything(seed: int, num_threads: int = 0) -> None:
    """Seed Python, NumPy, and torch, request deterministic kernels, and set CPU threads.

    ``num_threads`` of 0 keeps the torch default; larger values are capped at the CPU count.
    """
    if num_threads > 0:
        torch.set_num_threads(min(num_threads, os.cpu_count() or num_threads))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DeepRegressor:
    """Fit on a fold's fitting engines and predict RUL at validation endpoints.

    ``fit(frame)`` takes the fitting engines' labelled trajectories (with ``rul_piecewise``).
    A seeded share of those engines is held out for early stopping, so the fold's validation
    engines never influence training. ``predict(frame, rows)`` takes validation trajectories
    plus the endpoint row labels and returns non-negative RUL estimates in cycles.
    """

    def __init__(
        self,
        architecture: str,
        config: TrainingConfig,
        seed: int | None = None,
        target_column: str = TARGET_COLUMN,
    ) -> None:
        self.architecture = architecture
        self.config = config
        self.seed = config.seed if seed is None else seed
        self.target_column = target_column

    def fit(self, fitting: pd.DataFrame, epochs: int | None = None) -> "DeepRegressor":
        """Train with AdamW and MSE, restoring the best early-stopping epoch.

        With ``epochs`` set, train on every fitting engine for exactly that many epochs and
        keep the last one (no early-stopping holdout), as in the final refit.
        """
        deep = self.config.deep
        seed_everything(self.seed, deep.num_threads)
        started = time.perf_counter()
        self.builder_ = WindowBuilder(self.config).fit(fitting)
        if epochs is None:
            train_ids, stop_ids = split_early_stopping_engines(
                fitting["unit_id"].to_numpy(), deep.early_stopping_fraction, self.seed
            )
            x_stop, y_stop = self._tensors(fitting, stop_ids)
        else:
            train_ids, stop_ids = np.unique(fitting["unit_id"].to_numpy()), np.array([], dtype=int)
            x_stop = y_stop = None
        self.early_stopping_engines_ = stop_ids
        x_train, y_train = self._tensors(fitting, train_ids, deep.train_window_stride)
        self.network_ = make_network(
            self.architecture, self.builder_.window, self.builder_.n_features, self.config
        )
        self.n_parameters_ = sum(p.numel() for p in self.network_.parameters())
        optimiser = torch.optim.AdamW(
            self.network_.parameters(), lr=deep.learning_rate, weight_decay=deep.weight_decay
        )
        loss_fn = nn.MSELoss()
        generator = torch.Generator().manual_seed(self.seed)
        best_loss, best_state, best_epoch, history = float("inf"), None, 0, []
        for epoch in range(1, (epochs or deep.max_epochs) + 1):
            self.network_.train()
            order = torch.randperm(len(x_train[0]), generator=generator)
            for start in range(0, len(order), deep.batch_size):
                batch = order[start : start + deep.batch_size]
                optimiser.zero_grad()
                loss = loss_fn(self.network_(x_train[0][batch], x_train[1][batch]), y_train[batch])
                loss.backward()
                optimiser.step()
            if x_stop is None:
                history.append(float(loss.detach()))
                continue
            self.network_.eval()
            with torch.no_grad():
                stop_loss = float(loss_fn(self.network_(*x_stop), y_stop))
            history.append(stop_loss)
            if stop_loss < best_loss - 1e-9:
                best_loss, best_epoch = stop_loss, epoch
                best_state = copy.deepcopy(self.network_.state_dict())
            elif epoch - best_epoch >= deep.patience:
                break
        if best_state is not None:
            self.network_.load_state_dict(best_state)
        else:
            best_epoch, best_loss = epochs, history[-1]
        self.network_.eval()
        self.history_, self.best_epoch_ = history, best_epoch
        self.epochs_run_ = len(history)
        self.fit_seconds_ = time.perf_counter() - started
        LOGGER.info(
            "Trained deep model",
            extra={
                "details": {
                    "architecture": self.architecture,
                    "parameters": self.n_parameters_,
                    "train_windows": len(x_train[0]),
                    "threads": torch.get_num_threads(),
                    "seconds": round(self.fit_seconds_, 2),
                    "epochs": self.epochs_run_,
                    "best_epoch": best_epoch,
                    "best_stopping_mse": best_loss * self.config.rul_cap**2,
                }
            },
        )
        return self

    def predict(self, frame: pd.DataFrame, rows: pd.Index | None = None) -> NDArray[np.float64]:
        """Estimate RUL at ``rows`` (default: every row) from windows ending at those rows."""
        windows, mask = self.builder_.transform(frame, rows)
        with torch.no_grad():
            scaled = self.network_(torch.from_numpy(windows), torch.from_numpy(mask)).numpy()
        return np.maximum(scaled.astype(np.float64) * self.config.rul_cap, 0.0)

    def _tensors(
        self, frame: pd.DataFrame, engines: NDArray[np.integer], stride: int = 1
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Pre-build windows as tensors; ``stride`` keeps every n-th cycle of each engine.

        Windows are built from the complete history first, so thinning never changes
        what a kept window contains.
        """
        subset = frame.loc[frame["unit_id"].isin(engines)]
        windows, mask = self.builder_.transform(subset)
        if stride > 1:
            keep = ((subset["cycle"] - 1) % stride == 0).to_numpy()
            subset, windows, mask = subset.loc[keep], windows[keep], mask[keep]
        target = subset[self.target_column].to_numpy(dtype=np.float32) / self.config.rul_cap
        return (torch.from_numpy(windows), torch.from_numpy(mask)), torch.from_numpy(target)
