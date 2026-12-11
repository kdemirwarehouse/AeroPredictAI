import dataclasses

import numpy as np
import pytest

pytest.importorskip("torch")

from aeropredict.config import load_training_config  # noqa: E402
from aeropredict.data.preprocessing import add_training_rul  # noqa: E402
from aeropredict.deep.bundle import bundle_state, load_deep_bundle, save_deep_bundle  # noqa: E402
from aeropredict.deep.training import DeepRegressor  # noqa: E402


def test_reloaded_bundle_gives_identical_predictions(fleet, tmp_path) -> None:
    config = load_training_config()
    config = dataclasses.replace(config, deep=dataclasses.replace(config.deep, window=8))
    data = add_training_rul(fleet(units=8), config.rul_cap)
    seeds = [1, 2]
    members = [DeepRegressor("gru", config, seed).fit(data, epochs=2) for seed in seeds]
    assert all(
        member.epochs_run_ == 2 and len(member.early_stopping_engines_) == 0 for member in members
    )
    state = bundle_state(members, seeds, 2, {"note": "test"})
    path = tmp_path / "bundle.pt"
    save_deep_bundle(state, path)
    bundle = load_deep_bundle(path)
    expected = np.mean([m.predict(data) for m in members], axis=0)
    np.testing.assert_allclose(bundle.predict(data).to_numpy(), expected, rtol=0, atol=1e-9)
    assert bundle.predict_members(data).shape == (2, len(data))
    assert bundle.metadata == {"note": "test"} and bundle.state["seeds"] == seeds
    assert (bundle.predict(data) >= 0).all()
