import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aeropredict.config import load_training_config  # noqa: E402
from aeropredict.data.preprocessing import add_training_rul  # noqa: E402
from aeropredict.deep.models import (  # noqa: E402
    ARCHITECTURES,
    MaskedBatchNorm1d,
    make_network,
)
from aeropredict.deep.training import DeepRegressor  # noqa: E402

WINDOW, FEATURES, BATCH = 10, 5, 7
MASKED = ("lstm", "gru", "cnn", "cnn_v2", "transformer", "patchtst")
TRANSFORMERS = ("transformer", "patchtst")
CONVOLUTIONAL = ("cnn", "cnn_v2")


def batch(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(BATCH, WINDOW, FEATURES, generator=generator)
    real = torch.tensor([1, 2, 3, 5, 8, 10, 10])
    mask = torch.arange(WINDOW)[None, :] >= (WINDOW - real)[:, None]
    return x, mask


@pytest.mark.parametrize("name", list(ARCHITECTURES))
def test_models_map_windows_to_one_value_per_sample(name: str) -> None:
    network = make_network(name, WINDOW, FEATURES, load_training_config()).eval()
    x, mask = batch()
    assert network(x, mask).shape == (BATCH,)


@pytest.mark.parametrize("name", MASKED)
def test_padded_steps_do_not_change_masked_models(name: str) -> None:
    torch.manual_seed(0)
    network = make_network(name, WINDOW, FEATURES, load_training_config())
    x, mask = batch()
    altered = torch.where(mask[:, :, None], x, torch.full_like(x, 1e3) * torch.randn_like(x))
    for mode in (network.eval, network.train):
        mode()
        torch.manual_seed(1)
        first = network(x, mask)
        torch.manual_seed(1)
        second = network(altered, mask)
        torch.testing.assert_close(first, second, rtol=1e-4, atol=1e-4)
    network.eval()
    # Real steps still matter, so the equality above is not vacuous.
    changed = torch.where(mask[:, :, None], x + 1.0, x)
    assert not torch.allclose(network(x, mask), network(changed, mask))


@pytest.mark.parametrize("name", list(ARCHITECTURES))
def test_short_training_lowers_the_loss(name: str, fleet) -> None:
    config = load_training_config()
    config = dataclasses.replace(
        config, deep=dataclasses.replace(config.deep, window=10, max_epochs=6, patience=6)
    )
    data = add_training_rul(fleet(units=10), config.rul_cap)
    data["sensor_2"] = data["rul_piecewise"] / 50.0  # a learnable signal
    model = DeepRegressor(name, config, seed=3).fit(data)
    assert model.history_[-1] < model.history_[0]
    assert model.n_parameters_ > 0


@pytest.mark.parametrize("name", MASKED)
def test_same_seed_gives_same_prediction(name: str, fleet) -> None:
    config = load_training_config()
    config = dataclasses.replace(
        config, deep=dataclasses.replace(config.deep, window=10, max_epochs=2)
    )
    data = add_training_rul(fleet(units=8), config.rul_cap)
    fitting, validation = data[data["unit_id"] <= 6], data[data["unit_id"] > 6]
    rows = validation.groupby("unit_id").tail(3).index
    runs = [
        DeepRegressor(name, config, seed=4).fit(fitting).predict(validation, rows) for _ in (0, 1)
    ]
    np.testing.assert_array_equal(*runs)
    assert (runs[0] >= 0).all()


@pytest.mark.parametrize("name", CONVOLUTIONAL)
def test_conv1d_receives_batch_sensors_time(name: str) -> None:
    network = make_network(name, WINDOW, FEATURES, load_training_config()).eval()
    shapes: list[tuple[int, ...]] = []
    first = next(m for m in network.modules() if isinstance(m, torch.nn.Conv1d))
    first.register_forward_hook(lambda _m, inputs, _out: shapes.append(tuple(inputs[0].shape)))
    x, mask = batch()
    network(x, mask)
    assert WINDOW != FEATURES  # the two axes are distinguishable
    assert shapes == [(BATCH, FEATURES, WINDOW)]
    assert first.in_channels == FEATURES


@pytest.mark.parametrize("name", CONVOLUTIONAL)
def test_repeated_eval_predictions_are_identical(name: str) -> None:
    torch.manual_seed(0)
    network = make_network(name, WINDOW, FEATURES, load_training_config())
    x, mask = batch()
    network.train()
    network(x, mask)  # give the normalisation layers non-trivial running statistics
    network.eval()
    before = {k: v.clone() for k, v in network.state_dict().items()}
    first, second = network(x, mask), network(x, mask)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert all(torch.equal(before[k], v) for k, v in network.state_dict().items())


def test_cnn_v2_keeps_the_settings_of_cnn() -> None:
    models = load_training_config().deep.models
    assert models["cnn_v2"] == models["cnn"]


def test_masked_batchnorm_uses_real_steps_only() -> None:
    torch.manual_seed(0)
    x = torch.randn(6, 4, 12)
    keep = (
        torch.arange(12)[None, None, :] >= torch.tensor([0, 2, 5, 8, 11, 3])[:, None, None]
    ).float()
    junk = torch.where(keep.bool(), x, torch.full_like(x, 1e3))
    norm = MaskedBatchNorm1d(4).train()
    out = norm(junk, keep)
    real = x.permute(0, 2, 1)[keep[:, 0, :].bool()]  # (n_real, channels)
    expected = torch.nn.functional.batch_norm(real, None, None, training=True, eps=norm.eps)
    torch.testing.assert_close(
        out.permute(0, 2, 1)[keep[:, 0, :].bool()], expected, atol=1e-5, rtol=1e-5
    )
    # The running statistics also ignore the junk padding.
    assert float(norm.running_var.max()) < 5.0
    assert float(norm.running_mean.abs().max()) < 1.0


def test_cnn_v2_output_does_not_depend_on_other_samples_padding_values() -> None:
    torch.manual_seed(0)
    network = make_network("cnn_v2", WINDOW, FEATURES, load_training_config()).train()
    x, mask = batch()
    altered = torch.where(mask[:, :, None], x, torch.full_like(x, -7e2))
    network.eval()
    state = {k: v.clone() for k, v in network.state_dict().items()}
    network.train()
    torch.manual_seed(2)
    first = network(x, mask)
    network.load_state_dict(state)
    torch.manual_seed(2)
    second = network(altered, mask)
    torch.testing.assert_close(first, second, rtol=1e-4, atol=1e-4)


def long_batch(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch at the production window (W=30) with 15 sensors and mixed padding."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(6, 30, 15, generator=generator)
    real = torch.tensor([1, 4, 7, 16, 29, 30])
    return x, torch.arange(30)[None, :] >= (30 - real)[:, None]


@pytest.mark.parametrize("name", TRANSFORMERS)
def test_transformers_map_window_30_to_one_value_per_sample(name: str) -> None:
    network = make_network(name, 30, 15, load_training_config()).eval()
    x, mask = long_batch()
    output = network(x, mask)
    assert output.shape == (6,)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("name", TRANSFORMERS)
def test_transformer_padding_values_do_not_change_output(name: str) -> None:
    torch.manual_seed(0)
    network = make_network(name, 30, 15, load_training_config()).eval()
    x, mask = long_batch()
    altered = torch.where(mask[:, :, None], x, 1e3 * torch.randn_like(x))
    torch.testing.assert_close(network(x, mask), network(altered, mask), rtol=1e-4, atol=1e-4)
    real_changed = torch.where(mask[:, :, None], x + 1.0, x)
    assert not torch.allclose(network(x, mask), network(real_changed, mask))


def test_patchtst_makes_nine_patches_for_window_30() -> None:
    network = make_network("patchtst", 30, 15, load_training_config())
    assert network.n_patches == 9
    assert (network.patch_len, network.stride) == (6, 3)
    seen: list[tuple[int, ...]] = []
    network.encoder.register_forward_hook(
        lambda _m, inputs, _o: seen.append(tuple(inputs[0].shape))
    )
    x, mask = long_batch()
    network.eval()(x, mask)
    assert seen == [(6 * 15, 9, 64)]  # sensors folded into the batch axis, 9 patch tokens
