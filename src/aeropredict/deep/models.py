"""Network architectures. Every network maps (window, mask) to one scaled RUL per sample."""

from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from aeropredict.config import TrainingConfig


class WindowMLP(nn.Module):
    """Small MLP over the flattened window, used to validate the pipeline end to end.

    The padding mask is not used: edge-padded steps are constant copies of the first
    observation, so the MLP sees them as ordinary input.
    """

    def __init__(self, window: int, features: int, hidden: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        width = window * features
        for size in hidden:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
            width = size
        layers.append(nn.Linear(width, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return a (batch,) tensor of RUL divided by the training cap."""
        del mask
        return self.layers(x).squeeze(-1)


class RecurrentRegressor(nn.Module):
    """LSTM or GRU whose head reads the output at the last real time step.

    Windows are left-padded, so each sequence is shifted to start at its first real step and
    packed by its true length. Padded values are never processed, so they cannot change the
    result. The final hidden state of the top layer is the last real step's output.
    """

    def __init__(self, cell: str, features: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        recurrent = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.cell = cell
        self.rnn = recurrent(
            features, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return a (batch,) tensor of RUL divided by the training cap."""
        steps = x.shape[1]
        lengths = mask.sum(dim=1)
        index = (torch.arange(steps, device=x.device)[None, :] + (steps - lengths)[:, None]).clamp(
            max=steps - 1
        )
        shifted = torch.gather(x, 1, index[:, :, None].expand(-1, -1, x.shape[2]))
        packed = pack_padded_sequence(
            shifted, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, state = self.rnn(packed)
        last = state[0] if self.cell == "lstm" else state
        return self.head(last[-1]).squeeze(-1)


class MaskedCNN(nn.Module):
    """Stack of Conv1d blocks (kernel 5, ReLU, BatchNorm) with masked global average pooling.

    Inputs and every block output are multiplied by the mask, so padded steps carry zeros
    and contribute nothing to neighbouring convolutions or to the pooled summary.
    """

    def __init__(self, features: int, channels: list[int], kernel: int, dropout: float) -> None:
        super().__init__()
        blocks, width = [], features
        for size in channels:
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(width, size, kernel, padding=kernel // 2),
                    nn.ReLU(),
                    nn.BatchNorm1d(size),
                )
            )
            width = size
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return a (batch,) tensor of RUL divided by the training cap."""
        keep = mask[:, None, :].to(x.dtype)
        hidden = x.transpose(1, 2) * keep
        for block in self.blocks:
            hidden = block(hidden) * keep
        pooled = hidden.sum(dim=2) / keep.sum(dim=2).clamp(min=1.0)
        return self.head(pooled).squeeze(-1)


def _params(config: TrainingConfig, name: str) -> dict[str, Any]:
    return config.deep.models[name]


def _mlp(window: int, features: int, config: TrainingConfig) -> nn.Module:
    p = _params(config, "mlp")
    return WindowMLP(window, features, tuple(p["hidden"]), p["dropout"])


def _recurrent(cell: str) -> Callable[[int, int, TrainingConfig], nn.Module]:
    def build(window: int, features: int, config: TrainingConfig) -> nn.Module:
        p = _params(config, cell)
        return RecurrentRegressor(cell, features, p["hidden"], p["layers"], p["dropout"])

    return build


def _cnn(window: int, features: int, config: TrainingConfig) -> nn.Module:
    p = _params(config, "cnn")
    return MaskedCNN(features, list(p["channels"]), p["kernel"], p["dropout"])


ARCHITECTURES: dict[str, Callable[[int, int, TrainingConfig], nn.Module]] = {
    "mlp": _mlp,
    "lstm": _recurrent("lstm"),
    "gru": _recurrent("gru"),
    "cnn": _cnn,
}


def make_network(name: str, window: int, features: int, config: TrainingConfig) -> nn.Module:
    """Instantiate a registered architecture."""
    if name not in ARCHITECTURES:
        raise ValueError(
            f"Unknown deep architecture {name!r}; expected one of {list(ARCHITECTURES)}"
        )
    return ARCHITECTURES[name](window, features, config)
