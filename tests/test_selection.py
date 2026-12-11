import pandas as pd

from aeropredict.evaluation.selection import (
    build_selection,
    median_best_epochs,
    select_candidate,
)


def ranking(rows: list[tuple]) -> pd.DataFrame:
    frame = pd.DataFrame(
        rows,
        columns=["model", "rmse_mean", "phm_mean", "equal"],
    )
    return frame.assign(
        feature_mode="window",
        target="piecewise",
        rmse_std=1.0,
        rmse_ci_low=frame["rmse_mean"] - 1,
        rmse_ci_high=frame["rmse_mean"] + 1,
        rank=range(1, len(frame) + 1),
        indistinguishable_from_best=frame["equal"],
    )


def test_lowest_rmse_wins_when_nothing_is_equal() -> None:
    result = select_candidate(ranking([("gru", 17, 9, False), ("lstm", 18, 5, False)]))
    assert result["selected_fields"]["model"] == "gru" and len(result["equal_to_best"]) == 1


def test_equal_candidates_are_decided_by_phm() -> None:
    table = ranking([("gru", 17, 9.0, False), ("lstm", 17.5, 5.0, True), ("mlp", 17.6, 8, True)])
    assert select_candidate(table)["selected_fields"]["model"] == "lstm"


def test_phm_ties_fall_back_to_the_simplest_family() -> None:
    table = ranking([("gru", 17, 5.0, False), ("lstm", 17.5, 5.1, True), ("mlp", 17.6, 5.2, True)])
    assert select_candidate(table)["selected_fields"]["model"] == "mlp"


def test_selection_record_and_epoch_medians() -> None:
    card = {
        "ranking": ranking([("gru", 17, 9, False), ("dummy", 40, 1, False)]).to_dict("records"),
        "protocol": {"selection_max_rul": 150, "folds_used": 15},
    }
    metrics = pd.DataFrame({"model": ["gru"] * 3, "best_epoch": [10.0, 30.0, 20.0]})
    assert median_best_epochs(metrics) == {"gru": 20}
    record = build_selection(card, metrics)
    assert record["selected"].startswith("gru")
    assert record["family_best"]["GRU"]["final_epochs"] == 20 and "dummy" not in str(
        record["family_best"]
    )


def test_band_rmse_uses_half_open_bands() -> None:
    import numpy as np

    from aeropredict.evaluation.final import band_rmse

    truth = np.array([10.0, 30.0, 79.0, 80.0, 150.0])
    result = band_rmse(truth, truth + np.array([1.0, 2.0, 2.0, 3.0, 3.0]), 150)
    assert result == {"rmse_0-30": 1.0, "rmse_30-80": 2.0, "rmse_80-150": 3.0}
