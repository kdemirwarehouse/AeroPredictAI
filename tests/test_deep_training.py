import dataclasses

import numpy as np
import pytest

pytest.importorskip("torch")

from aeropredict.config import load_training_config  # noqa: E402
from aeropredict.data.preprocessing import add_training_rul  # noqa: E402
from aeropredict.deep.training import DeepRegressor  # noqa: E402
from aeropredict.deep.windows import WindowBuilder  # noqa: E402


def small_config():
    config = load_training_config()
    return dataclasses.replace(
        config,
        deep=dataclasses.replace(
            config.deep,
            window=8,
            max_epochs=2,
            models={**config.deep.models, "mlp": {"hidden": [8], "dropout": 0.1}},
        ),
    )


def test_same_seed_gives_identical_predictions(fleet) -> None:
    config = small_config()
    data = add_training_rul(fleet(units=8), config.rul_cap)
    fitting, validation = data[data["unit_id"] <= 6], data[data["unit_id"] > 6]
    rows = validation.groupby("unit_id").tail(3).index
    first = DeepRegressor("mlp", config, seed=5).fit(fitting).predict(validation, rows)
    second = DeepRegressor("mlp", config, seed=5).fit(fitting).predict(validation, rows)
    np.testing.assert_array_equal(first, second)
    other = DeepRegressor("mlp", config, seed=6).fit(fitting).predict(validation, rows)
    assert not np.array_equal(first, other)
    assert (first >= 0).all() and len(first) == len(rows)


def test_early_stopping_engines_come_from_fitting_engines_only(fleet) -> None:
    config = small_config()
    data = add_training_rul(fleet(units=10), config.rul_cap)
    fitting, validation = data[data["unit_id"] <= 8], data[data["unit_id"] > 8]
    model = DeepRegressor("mlp", config, seed=1).fit(fitting)
    stopping = set(model.early_stopping_engines_)
    assert stopping and stopping <= set(fitting["unit_id"])
    assert stopping.isdisjoint(validation["unit_id"])
    assert 1 <= model.best_epoch_ <= model.epochs_run_ <= 2
    assert model.fit_seconds_ > 0


def test_unknown_architecture_is_rejected(fleet) -> None:
    config = small_config()
    data = add_training_rul(fleet(units=4), config.rul_cap)
    with pytest.raises(ValueError, match="Unknown deep architecture"):
        DeepRegressor("transformer", config).fit(data)


def test_predictions_are_never_negative(fleet) -> None:
    config = small_config()
    data = add_training_rul(fleet(units=6), config.rul_cap)
    model = DeepRegressor("mlp", config, seed=2).fit(data)
    model.network_.layers[-1].bias.data.fill_(-50.0)
    assert (model.predict(data) == 0).all()


def test_train_window_stride_thins_windows_without_changing_them(fleet) -> None:
    config = small_config()
    data = add_training_rul(fleet(units=6), config.rul_cap)
    model = DeepRegressor("mlp", config, seed=1)
    model.builder_ = WindowBuilder(config).fit(data)
    engines = data["unit_id"].unique()
    (full, _), _ = model._tensors(data, engines, 1)
    (thin, _), target = model._tensors(data, engines, 2)
    keep = ((data["cycle"] - 1) % 2 == 0).to_numpy()
    assert len(thin) == keep.sum() == len(target)
    np.testing.assert_array_equal(thin.numpy(), full.numpy()[keep])
