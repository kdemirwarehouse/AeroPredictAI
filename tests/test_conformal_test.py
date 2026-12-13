import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from aeropredict.evaluation.conformal import make_calibration, save_calibration
from aeropredict.evaluation.conformal_test import (
    INTERVALS_FILE,
    RESULT_FILE,
    run_conformal_test,
    score_endpoints,
)


def write_fixture(directory, engines: int = 40, endpoints: int = 3) -> None:
    """Fake OOF predictions, a selection file, and a few test endpoints with distinct labels."""
    rng = np.random.default_rng(0)
    unit = np.repeat(np.arange(engines), 5)
    pred = rng.uniform(20, 120, len(unit))
    oof = pd.DataFrame(
        {
            "unit_id": unit,
            "fold": unit % 5,
            "repeat": 0,
            "cutoff_cycle": 1,
            "true_rul": pred + rng.normal(0, 8, len(unit)),
            "model": "gru",
            "feature_mode": "window",
            "target": "piecewise",
            "predicted_rul": pred,
        }
    )
    oof.to_csv(directory / "cv_predictions.csv", index=False)
    (directory / "conformal_selection.json").write_text(json.dumps({"selected": "m1_symmetric"}))
    test = pd.DataFrame(
        {
            "unit_id": [30, 10, 20][:endpoints],  # deliberately not sorted
            "cycle": [100, 110, 120][:endpoints],
            "rul": [11, 77, 140][:endpoints],
            "model": "gru",
            "predicted_rul": [15.0, 70.0, 100.0][:endpoints],
        }
    )
    other = test.assign(model="lstm", predicted_rul=1e6)
    pd.concat([test, other]).to_csv(directory / "day2_official_test_predictions.csv", index=False)


def test_three_engine_alignment_keeps_each_engines_own_truth(tmp_path) -> None:
    write_fixture(tmp_path)
    summary = run_conformal_test(tmp_path, expected_endpoints=3)
    out = pd.read_csv(tmp_path / INTERVALS_FILE)
    assert out["unit_id"].tolist() == [30, 10, 20]
    assert out["rul"].tolist() == [11, 77, 140]
    assert out["predicted_rul"].tolist() == [15.0, 70.0, 100.0]  # GRU rows only, in file order
    assert (out["lower_90"] <= out["predicted_rul"]).all() and (out["lower_90"] >= 0).all()
    assert (out["lower_80"] >= out["lower_90"]).all() and (out["upper_80"] <= out["upper_90"]).all()
    assert summary["endpoints"] == 3 and summary["method"] == "m1_symmetric"
    # Hand check of the coverage: an engine counts as covered iff lower <= rul <= upper.
    covered = ((out["rul"] >= out["lower_90"]) & (out["rul"] <= out["upper_90"])).mean()
    assert summary["metrics"]["90"]["all"]["coverage"] == pytest.approx(covered)


def test_second_run_is_refused_without_force(tmp_path) -> None:
    write_fixture(tmp_path)
    run_conformal_test(tmp_path, expected_endpoints=3)
    assert (tmp_path / RESULT_FILE).exists()
    with pytest.raises(FileExistsError):
        run_conformal_test(tmp_path, expected_endpoints=3)
    run_conformal_test(tmp_path, force=True, expected_endpoints=3)


def test_wrong_endpoint_count_is_rejected(tmp_path) -> None:
    write_fixture(tmp_path)
    with pytest.raises(ValueError, match="Expected 100"):
        run_conformal_test(tmp_path)
    assert not (tmp_path / RESULT_FILE).exists()


def test_duplicate_engines_are_rejected() -> None:
    calibration = make_calibration(np.array([10.0, 20.0]), np.array([12.0, 18.0]), np.array([1, 2]))
    frame = pd.DataFrame({"unit_id": [1, 1], "rul": [5, 6], "predicted_rul": [4.0, 7.0]})
    with pytest.raises(ValueError):
        score_endpoints(frame, calibration, "m1_symmetric")


def test_bundle_predict_interval_reads_the_calibration_beside_the_bundle(fleet, tmp_path) -> None:
    pytest.importorskip("torch")
    from aeropredict.config import load_training_config
    from aeropredict.data.preprocessing import add_training_rul
    from aeropredict.deep.bundle import bundle_state, load_deep_bundle, save_deep_bundle
    from aeropredict.deep.training import DeepRegressor

    config = load_training_config()
    config = dataclasses.replace(config, deep=dataclasses.replace(config.deep, window=8))
    data = add_training_rul(fleet(units=8), config.rul_cap)
    member = DeepRegressor("gru", config, 1).fit(data, epochs=2)
    save_deep_bundle(bundle_state([member], [1], 2, {}), tmp_path / "model.pt")
    bundle = load_deep_bundle(tmp_path / "model.pt")
    with pytest.raises(FileNotFoundError):
        bundle.predict_interval(data)
    rng = np.random.default_rng(0)
    pred = rng.uniform(10, 100, 200)
    calibration = make_calibration(pred, pred + rng.normal(0, 10, 200), np.arange(200))
    save_calibration(tmp_path / "model_conformal.json", calibration, "m1_symmetric")
    interval = bundle.predict_interval(data, 0.9)
    assert list(interval.columns) == ["lower", "prediction", "upper"]
    assert interval.index.equals(data.index)
    np.testing.assert_allclose(interval["prediction"], bundle.predict(data))
    assert (interval["lower"] >= 0).all() and (interval["upper"] >= interval["prediction"]).all()
    # The stored method can be overridden; every method reads the same calibration residuals.
    m4 = bundle.predict_interval(data, 0.9, method="m4_normalized")
    assert not np.allclose(m4["upper"] - m4["lower"], interval["upper"] - interval["lower"])
    with pytest.raises(ValueError, match="Unknown method"):
        bundle.predict_interval(data, 0.9, method="nope")
    wide = bundle.predict_interval(data, 0.95)
    assert (wide["upper"] - wide["lower"] >= interval["upper"] - interval["lower"] - 1e-9).all()


def write_v2_selection(directory, selected: str) -> None:
    (directory / "conformal_v2_selection.json").write_text(json.dumps({"selected": selected}))


def test_v2_test_refuses_to_run_while_m1_is_selected(tmp_path) -> None:
    from aeropredict.evaluation.conformal_test import RESULT_FILE_V2, run_conformal_v2_test

    write_fixture(tmp_path)
    write_v2_selection(tmp_path, "m1_symmetric")
    with pytest.raises(ValueError, match="kept M1"):
        run_conformal_v2_test(tmp_path, "m1_symmetric", expected_endpoints=3)
    with pytest.raises(ValueError, match="kept M1"):
        run_conformal_v2_test(tmp_path, "m4_normalized", expected_endpoints=3)
    assert not (tmp_path / RESULT_FILE_V2).exists()


def test_v2_test_scores_only_the_selected_method_once_with_aligned_rows(tmp_path) -> None:
    from aeropredict.evaluation.conformal_test import (
        INTERVALS_FILE_V2,
        RESULT_FILE_V2,
        run_conformal_v2_test,
    )

    write_fixture(tmp_path)
    write_v2_selection(tmp_path, "m4_normalized")
    with pytest.raises(ValueError, match="refusing"):
        run_conformal_v2_test(tmp_path, "m4a_normalized_asymmetric", expected_endpoints=3)
    with pytest.raises(ValueError, match="Unknown"):
        run_conformal_v2_test(tmp_path, "m3_mondrian", expected_endpoints=3)
    assert not (tmp_path / RESULT_FILE_V2).exists()
    summary = run_conformal_v2_test(tmp_path, "m4_normalized", expected_endpoints=3)
    out = pd.read_csv(tmp_path / INTERVALS_FILE_V2)
    assert out["unit_id"].tolist() == [30, 10, 20] and out["rul"].tolist() == [11, 77, 140]
    assert out["predicted_rul"].tolist() == [15.0, 70.0, 100.0]
    assert summary["method"] == "m4_normalized" and summary["adr"] == 16
    # M4 width is proportional to pred + 10 where the lower bound is not clipped: the 100-cycle
    # estimate gets a wider interval than the 15-cycle one.
    half = (out["upper_90"] - out["predicted_rul"]).to_numpy()
    assert half[2] / half[0] == pytest.approx((100.0 + 10.0) / (15.0 + 10.0))
    covered = ((out["rul"] >= out["lower_90"]) & (out["rul"] <= out["upper_90"])).mean()
    assert summary["metrics"]["90"]["all"]["coverage"] == pytest.approx(covered)
    assert not (tmp_path / "day3_conformal_test.json").exists()  # ADR 011 outputs are separate
    with pytest.raises(FileExistsError):
        run_conformal_v2_test(tmp_path, "m4_normalized", expected_endpoints=3)
    run_conformal_v2_test(tmp_path, "m4_normalized", force=True, expected_endpoints=3)
