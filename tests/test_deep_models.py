import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aeropredict.config import load_training_config  # noqa: E402
from aeropredict.data.preprocessing import add_training_rul  # noqa: E402
from aeropredict.deep.models import ARCHITECTURES, make_network  # noqa: E402
from aeropredict.deep.training import DeepRegressor  # noqa: E402

WINDOW, FEATURES, BATCH = 10, 5, 7
MASKED = ("lstm", "gru", "cnn")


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
