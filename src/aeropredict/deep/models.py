"""Network architectures. Every network maps (window, mask) to one scaled RUL per sample."""

from collections.abc import Callable

import torch
from torch import nn

from aeropredict.config import TrainingConfig


class WindowMLP(nn.Module):
    """Small MLP over the flattened window, used to validate the pipeline end to end.

    The padding mask is accepted for interface parity with future sequence models and is
    not used: edge-padded steps are already constant copies of the first observation.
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


def _mlp(window: int, features: int, config: TrainingConfig) -> nn.Module:
    return WindowMLP(window, features, config.deep.mlp_hidden, config.deep.mlp_dropout)


ARCHITECTURES: dict[str, Callable[[int, int, TrainingConfig], nn.Module]] = {"mlp": _mlp}


def make_network(name: str, window: int, features: int, config: TrainingConfig) -> nn.Module:
    """Instantiate a registered architecture."""
    if name not in ARCHITECTURES:
        raise ValueError(
            f"Unknown deep architecture {name!r}; expected one of {list(ARCHITECTURES)}"
        )
    return ARCHITECTURES[name](window, features, config)
