"""Network architectures. Every network maps (window, mask) to one scaled RUL per sample."""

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


class MaskedBatchNorm1d(nn.Module):
    """BatchNorm over (batch, time) positions that counts only real (unmasked) steps.

    ``nn.BatchNorm1d`` pools every position, so zeroed padding shifts the mean and shrinks the
    variance in training and pollutes the running statistics used in evaluation. Here the batch
    mean and variance, and so the running averages, come from real steps only. Evaluation mode
    uses the running statistics and is deterministic.
    """

    def __init__(self, channels: int, momentum: float = 0.1, eps: float = 1e-5) -> None:
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_var", torch.ones(channels))

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """Normalise ``x`` (batch, channels, time) using ``keep`` (batch, 1, time) as 0/1 weights."""
        if self.training:
            count = keep.sum().clamp(min=1.0)
            mean = (x * keep).sum(dim=(0, 2)) / count
            centred = (x - mean[None, :, None]) * keep
            var = centred.pow(2).sum(dim=(0, 2)) / count
            with torch.no_grad():
                unbiased = var * count / (count - 1.0).clamp(min=1.0)
                self.running_mean.lerp_(mean, self.momentum)
                self.running_var.lerp_(unbiased, self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        scaled = (x - mean[None, :, None]) / torch.sqrt(var[None, :, None] + self.eps)
        return scaled * self.weight[None, :, None] + self.bias[None, :, None]


class MaskedCNNv2(nn.Module):
    """``MaskedCNN`` with BatchNorm statistics computed over real steps only (ADR 009).

    The channels, kernel, activation order, dropout, and masked pooling are those of ``cnn``.
    Only the normalisation changes, so padded steps affect neither the activations nor any
    normalisation statistic.
    """

    def __init__(self, features: int, channels: list[int], kernel: int, dropout: float) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        width = features
        for size in channels:
            self.convs.append(nn.Conv1d(width, size, kernel, padding=kernel // 2))
            self.norms.append(MaskedBatchNorm1d(size))
            width = size
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return a (batch,) tensor of RUL divided by the training cap."""
        keep = mask[:, None, :].to(x.dtype)
        hidden = x.transpose(1, 2) * keep  # (batch, sensors, time), as Conv1d expects
        for conv, norm in zip(self.convs, self.norms, strict=True):
            hidden = norm(torch.relu(conv(hidden)), keep) * keep
        pooled = hidden.sum(dim=2) / keep.sum(dim=2).clamp(min=1.0)
        return self.head(pooled).squeeze(-1)


def _encoder(d_model: int, heads: int, layers: int, feedforward: int, dropout: float) -> nn.Module:
    """Pre-norm Transformer encoder with GELU. Nested tensors are off so train and eval agree."""
    layer = nn.TransformerEncoderLayer(
        d_model,
        heads,
        feedforward,
        dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(
        layer, layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
    )


def _masked_mean(tokens: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """Average ``tokens`` (batch, steps, dim) over steps where ``real`` (batch, steps) is True."""
    weight = real[:, :, None].to(tokens.dtype)
    return (tokens * weight).sum(dim=1) / weight.sum(dim=1).clamp(min=1.0)


class TransformerRegressor(nn.Module):
    """Vanilla Transformer encoder over the window's time steps (ADR 010).

    Padded steps are zeroed, excluded as attention keys, and left out of the masked mean
    pooling, so their values cannot change the output. Positions index the window, so the
    last real step is always at position ``window - 1``.
    """

    def __init__(
        self,
        window: int,
        features: int,
        d_model: int,
        heads: int,
        layers: int,
        feedforward: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embed = nn.Linear(features, d_model)
        self.position = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.encoder = _encoder(d_model, heads, layers, feedforward, dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return a (batch,) tensor of RUL divided by the training cap."""
        tokens = self.embed(x * mask[:, :, None].to(x.dtype)) + self.position
        encoded = self.encoder(tokens, src_key_padding_mask=~mask)
        return self.head(_masked_mean(encoded, mask)).squeeze(-1)


class PatchTST(nn.Module):
    """Channel-independent PatchTST-style model (ADR 010).

    Every sensor is its own series, cut into patches of ``patch_len`` steps with ``stride``.
    One encoder with shared weights processes all sensors (folded into the batch axis). A patch
    is masked when all its steps are padding. Each sensor's tokens are averaged over real patches
    and the sensor representations are concatenated before the regression head.
    """

    def __init__(
        self,
        window: int,
        features: int,
        patch_len: int,
        stride: int,
        d_model: int,
        heads: int,
        layers: int,
        feedforward: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if window < patch_len:
            raise ValueError("window must be at least patch_len")
        self.patch_len, self.stride, self.features = patch_len, stride, features
        # Leading steps that no patch covers are dropped, so the newest step is always covered
        # (zero for the production window of 30 steps).
        self.skipped = (window - patch_len) % stride
        self.n_patches = (window - patch_len) // stride + 1
        self.embed = nn.Linear(patch_len, d_model)
        self.position = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.encoder = _encoder(d_model, heads, layers, feedforward, dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(features * d_model, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return a (batch,) tensor of RUL divided by the training cap."""
        batch = x.shape[0]
        series = (x * mask[:, :, None].to(x.dtype)).transpose(1, 2)[:, :, self.skipped :]
        patches = series.unfold(2, self.patch_len, self.stride)  # (batch, sensors, patches, len)
        real = mask[:, self.skipped :].unfold(1, self.patch_len, self.stride).any(dim=2)
        tokens = self.embed(patches.reshape(batch * self.features, self.n_patches, -1))
        real = real.repeat_interleave(self.features, dim=0)
        encoded = self.encoder(tokens + self.position, src_key_padding_mask=~real)
        pooled = _masked_mean(encoded, real).reshape(batch, -1)  # sensors concatenated
        return self.head(pooled).squeeze(-1)


ARCHITECTURES = ("mlp", "lstm", "gru", "cnn", "cnn_v2", "transformer", "patchtst")


def build_network(name: str, window: int, features: int, params: dict[str, Any]) -> nn.Module:
    """Instantiate an architecture from explicit hyperparameters (used by saved bundles)."""
    if name == "mlp":
        return WindowMLP(window, features, tuple(params["hidden"]), params["dropout"])
    if name in ("lstm", "gru"):
        return RecurrentRegressor(
            name, features, params["hidden"], params["layers"], params["dropout"]
        )
    if name == "cnn":
        return MaskedCNN(features, list(params["channels"]), params["kernel"], params["dropout"])
    if name == "cnn_v2":
        return MaskedCNNv2(features, list(params["channels"]), params["kernel"], params["dropout"])
    if name == "transformer":
        return TransformerRegressor(
            window,
            features,
            params["d_model"],
            params["heads"],
            params["layers"],
            params["feedforward"],
            params["dropout"],
        )
    if name == "patchtst":
        return PatchTST(
            window,
            features,
            params["patch_len"],
            params["stride"],
            params["d_model"],
            params["heads"],
            params["layers"],
            params["feedforward"],
            params["dropout"],
        )
    raise ValueError(f"Unknown deep architecture {name!r}; expected one of {list(ARCHITECTURES)}")


def make_network(name: str, window: int, features: int, config: TrainingConfig) -> nn.Module:
    """Instantiate an architecture with the hyperparameters from ``config.deep.models``."""
    if name not in ARCHITECTURES:
        raise ValueError(
            f"Unknown deep architecture {name!r}; expected one of {list(ARCHITECTURES)}"
        )
    return build_network(name, window, features, config.deep.models[name])
