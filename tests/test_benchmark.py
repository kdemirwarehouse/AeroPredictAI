import dataclasses

import numpy as np
import pandas as pd

from aeropredict.config import ProtocolConfig
from aeropredict.evaluation.benchmark import (
    CANDIDATE,
    assign_band,
    band_labels,
    bootstrap_totals,
    build_benchmark_card,
    engine_stats,
    resample_counts,
    select_main,
)

PROTOCOL = dataclasses.replace(
    ProtocolConfig(), n_folds=2, n_repeats=3, bootstrap_resamples=200, selection_max_rul=150
)
NOISE = {"good": 3.0, "ok": 10.0, "twin": 3.3}


def synthetic(far_error: dict[str, float] | None = None) -> pd.DataFrame:
    """Two folds x three repeats over 20 engines with 5 cutoffs each and three candidates."""
    rng = np.random.default_rng(1)
    rows = []
    for repeat in range(PROTOCOL.n_repeats):
        for unit in range(1, 21):
            fold = unit % PROTOCOL.n_folds
            for true in np.linspace(10, 190, 5) + rng.integers(0, 3):
                base = {"unit_id": unit, "fold": fold, "repeat": repeat, "true_rul": float(true)}
                for name, scale in NOISE.items():
                    error = rng.normal() * scale
                    if true > 150 and far_error and name in far_error:
                        error = far_error[name]
                    rows.append(
                        {
                            **base,
                            "cutoff_cycle": int(true),
                            "model": name,
                            "feature_mode": "snapshot",
                            "target": "linear",
                            "predicted_rul": true + error,
                        }
                    )
    return pd.DataFrame(rows)


def test_bootstrap_resamples_whole_engines() -> None:
    counts = resample_counts(n_engines=6, n_resamples=300, seed=0)
    assert counts.shape == (300, 6) and (counts.sum(axis=1) == 6).all()
    # Engines with different numbers of cutoffs: a row-level bootstrap would keep n constant.
    stats = np.zeros((1, 6, 4))
    stats[0, :, 0] = [1, 1, 1, 9, 9, 9]
    stats[0, :, 1] = stats[0, :, 0] * 4.0
    totals = bootstrap_totals(stats, counts)
    assert totals.shape == (1, 300, 4)
    np.testing.assert_allclose(totals[0, :, 0], counts @ stats[0, :, 0])
    assert len(np.unique(totals[0, :, 0])) > 5
    # Whole engines enter together: squared error is exactly 4 per cutoff in every resample.
    np.testing.assert_allclose(totals[0, :, 1] / totals[0, :, 0], 4.0)
    assert np.array_equal(counts, resample_counts(6, 300, 0))


def test_engine_stats_sum_all_cutoffs_of_an_engine() -> None:
    candidates, stats = engine_stats(select_main(synthetic(), 150))
    assert len(candidates) == 3 and stats.shape == (3, 20, 4)
    assert (stats[:, :, 0] == 3 * 4).all()  # three repeats x four cutoffs with RUL <= 150


def test_band_boundaries() -> None:
    values = [0, 29.9, 30, 79.9, 80, 150, 150.1, 151, 400]
    assert list(assign_band(np.array(values), 150)) == [
        "0-30",
        "0-30",
        "30-80",
        "30-80",
        "80-150",
        "80-150",
        "150+",
        "150+",
        "150+",
    ]
    assert band_labels(150) == ["0-30", "30-80", "80-150", "150+"]


def test_rul_above_threshold_is_excluded_from_main_metric() -> None:
    data = synthetic(far_error={"good": 500.0})
    assert select_main(data, 150)["true_rul"].le(150).all()
    card = build_benchmark_card(data, PROTOCOL, seed=0)
    ranking = {row["model"]: row for row in card["ranking"]}
    assert ranking["good"]["rank"] == 1  # huge errors above 150 do not demote it
    assert ranking["good"]["rmse_mean"] < 5 and ranking["good"]["rmse_ci_high"] < 5
    assert ranking["good"]["rmse_all_ruls"] > 50  # but they show up when all RUL is used
    bands = {(r["model"], r["rul_band"]): r for r in card["bands"]}
    assert bands[("good", "150+")]["rmse"] == 500.0
    assert bands[("good", "150+")]["bias"] == 500.0


def test_first_places_sum_to_number_of_folds_and_pairing() -> None:
    card = build_benchmark_card(synthetic(), PROTOCOL, seed=0)
    n_folds = PROTOCOL.n_folds * PROTOCOL.n_repeats
    assert card["stability"]["n_folds"] == n_folds
    assert sum(row["first_places"] for row in card["ranking"]) == n_folds
    assert card["stability"]["n_pairs"] == n_folds * (n_folds - 1) // 2
    by_name = {row["model"]: row for row in card["ranking"]}
    assert by_name["ok"]["rank"] == 3 and not by_name["ok"]["indistinguishable_from_best"]
    assert by_name["ok"]["diff_ci_low"] > 0
    second = card["ranking"][1]
    assert second["model"] in {"good", "twin"} and second["indistinguishable_from_best"]
    assert second["diff_ci_low"] <= 0 <= second["diff_ci_high"]
    assert set(CANDIDATE) <= set(card["ranking"][0])
