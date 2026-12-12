import math

import numpy as np
import pandas as pd
import pytest

from aeropredict.evaluation.conformal import (
    METHODS,
    bucket_of,
    cross_conformal_fold_metrics,
    engine_weights,
    interval_frame,
    load_calibration,
    make_calibration,
    predict_bounds,
    residual_quantiles,
    save_calibration,
    select_method,
    summarize_folds,
    weighted_upper_quantile,
)


def synthetic_oof(engines: int = 400, sigma: float = 10.0, seed: int = 0) -> pd.DataFrame:
    """Five folds of engines, five cutoffs each; truth = prediction + Gaussian noise."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(engines), 5)
    prediction = rng.uniform(20, 120, size=len(unit))
    return pd.DataFrame(
        {
            "repeat": 0,
            "fold": unit % 5,
            "unit_id": unit,
            "predicted_rul": prediction,
            "true_rul": prediction + rng.normal(0, sigma, size=len(unit)),
        }
    )


def test_weighted_quantile_uses_the_finite_sample_rule() -> None:
    values, weights = np.arange(1.0, 10.0), np.ones(9)
    assert weighted_upper_quantile(values, weights, 0.8) == 8.0  # ceil(0.8 * 10) = 8th value
    assert math.isinf(weighted_upper_quantile(values, weights, 0.95))  # 9.5 > 9
    assert math.isinf(weighted_upper_quantile(np.array([]), np.array([]), 0.5))


def test_every_engine_gets_equal_total_weight() -> None:
    units = np.array([1, 1, 1, 1, 1, 2, 2, 3])
    weights = engine_weights(units)
    assert [weights[units == u].sum() for u in (1, 2, 3)] == pytest.approx([1.0, 1.0, 1.0])
    assert weights[0] == pytest.approx(0.2)


def test_calibration_ignores_cutoffs_above_the_selection_range() -> None:
    calibration = make_calibration(
        np.array([50.0, 60.0, 70.0]), np.array([55.0, 160.0, 65.0]), np.array([1, 1, 2])
    )
    assert len(calibration) == 2


def test_cross_conformal_calibration_excludes_the_target_fold() -> None:
    frame = synthetic_oof(engines=100, sigma=0.0)
    rng = np.random.default_rng(1)
    other = frame["fold"] != 0
    frame.loc[other, "true_rul"] = frame.loc[other, "predicted_rul"] + rng.choice(
        [-1.0, 1.0], size=int(other.sum())
    )
    frame.loc[~other, "predicted_rul"] = frame.loc[~other, "true_rul"] + 500.0  # huge residuals
    metrics = cross_conformal_fold_metrics(frame, ("m1_symmetric",), (0.9,))
    fold0 = metrics[(metrics["fold"] == 0) & (metrics["band"] == "all")].iloc[0]
    # Calibrated only on the +-1 residuals of folds 1-4: a width of 2 and no coverage.
    assert fold0["width"] == pytest.approx(2.0)
    assert fold0["coverage"] == 0.0
    # The huge residuals of fold 0 do widen the intervals of the other folds.
    fold1 = metrics[(metrics["fold"] == 1) & (metrics["band"] == "all")].iloc[0]
    assert fold1["width"] > 2.0


def test_mondrian_buckets_follow_the_prediction_not_the_truth() -> None:
    edges = bucket_of(np.array([0.0, 39.9, 40.0, 79.9, 80.0, 124.9, 125.0, 300.0]))
    assert edges.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    rng = np.random.default_rng(2)
    prediction = np.r_[rng.uniform(0, 39, 300), rng.uniform(80, 124, 300)]
    scale = np.r_[np.full(300, 1.0), np.full(300, 30.0)]
    true = prediction + rng.normal(0, 1, 600) * scale
    calibration = make_calibration(prediction, true, np.arange(600))
    q_lo, q_hi = residual_quantiles(calibration, "m3_mondrian", 0.9, np.array([20.0, 100.0, 20.0]))
    assert q_hi[1] > 10 * q_hi[0]  # the wide bucket is chosen by the prediction only
    assert q_hi[0] == q_hi[2]  # nothing about a truth enters the call
    assert q_lo.shape == q_hi.shape == (3,)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("level", [0.8, 0.9])
def test_coverage_is_close_to_the_target_for_a_known_distribution(
    method: str, level: float
) -> None:
    metrics = cross_conformal_fold_metrics(synthetic_oof(), (method,), (level,))
    summary = summarize_folds(metrics)
    coverage = summary[summary["band"] == "le150"]["coverage"].iloc[0]
    assert abs(coverage - level) < 0.035


def test_lower_bound_never_goes_below_zero() -> None:
    calibration = make_calibration(
        np.full(60, 50.0), 50.0 + np.r_[np.full(30, 40.0), np.full(30, -40.0)], np.arange(60)
    )
    for method in METHODS:
        lower, upper = predict_bounds(calibration, method, 0.9, np.array([0.0, 2.0, 100.0]))
        assert (lower >= 0).all() and (upper >= lower).all()


def test_selection_prefers_the_simpler_method_on_a_tie_and_filters_by_coverage() -> None:
    def table(rows: dict[str, tuple[float, float, float]]) -> pd.DataFrame:
        out = []
        for method, (cov80, cov90, width) in rows.items():
            for level, cov in ((0.8, cov80), (0.9, cov90)):
                out.append({"method": method, "level": level, "band": "le150", "coverage": cov})
                out.append(
                    {
                        "method": method,
                        "level": level,
                        "band": "0-80",
                        "coverage": cov,
                        "width": width,
                    }
                )
        return pd.DataFrame(out)

    tied = select_method(
        table(
            {
                "m1_symmetric": (0.8, 0.9, 50.0),
                "m2_asymmetric": (0.8, 0.9, 49.5),
                "m3_mondrian": (0.8, 0.9, 50.0),
            }
        )
    )
    assert tied["selected"] == "m1_symmetric"
    narrow = select_method(
        table(
            {
                "m1_symmetric": (0.8, 0.9, 50.0),
                "m2_asymmetric": (0.8, 0.9, 40.0),
                "m3_mondrian": (0.9, 0.99, 10.0),
            }
        )
    )
    assert narrow["selected"] == "m2_asymmetric"  # m3 is too far from the target coverage


def test_interval_file_round_trip(tmp_path) -> None:
    frame = synthetic_oof(engines=50)
    calibration = make_calibration(frame["predicted_rul"], frame["true_rul"], frame["unit_id"])
    save_calibration(tmp_path / "c.json", calibration, "m2_asymmetric")
    loaded, method = load_calibration(tmp_path / "c.json")
    assert method == "m2_asymmetric"
    prediction = np.array([10.0, 60.0, 110.0])
    before = interval_frame(calibration, method, 0.9, prediction)
    after = interval_frame(loaded, method, 0.9, prediction)
    pd.testing.assert_frame_equal(before, after)
    assert (after["lower"] <= after["prediction"]).all()
    with pytest.raises(ValueError):
        interval_frame(loaded, method, 1.0, prediction)
