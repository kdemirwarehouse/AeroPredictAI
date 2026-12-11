import dataclasses

import pandas as pd
import pytest

from aeropredict.config import load_training_config
from aeropredict.data.preprocessing import add_training_rul
from aeropredict.evaluation.benchmark import build_benchmark_card, restrict_to_common_folds
from aeropredict.evaluation.cross_validation import evaluate_fold, merge_results, protocol_folds
from tests.test_benchmark import PROTOCOL, synthetic


def test_merge_keeps_other_models_and_replaces_rerun_ones() -> None:
    old = pd.DataFrame({"model": ["xgboost", "mlp", "mlp"], "value": [1, 2, 3]})
    new = pd.DataFrame({"model": ["mlp"], "value": [9]})
    merged = merge_results(old, new)
    assert merged.sort_values("model")["value"].tolist() == [9, 1]
    assert merge_results(None, new).equals(new)


def test_card_compares_partially_covered_candidates_on_common_folds() -> None:
    data = synthetic()
    partial = data.loc[~data["model"].eq("twin") | data["repeat"].eq(0)]
    restricted, used, available = restrict_to_common_folds(partial)
    assert (used, available) == (PROTOCOL.n_folds, PROTOCOL.n_folds * PROTOCOL.n_repeats)
    assert restricted["repeat"].eq(0).all()
    card = build_benchmark_card(partial, PROTOCOL, seed=0)
    assert card["protocol"]["folds_used"] == used and card["stability"]["n_folds"] == used
    assert len(card["ranking"]) == 3


def test_deep_model_rows_use_the_cv_prediction_format(fleet) -> None:
    pytest.importorskip("torch")
    config = load_training_config()
    config = dataclasses.replace(
        config,
        deep=dataclasses.replace(
            config.deep,
            window=8,
            max_epochs=2,
            models={**config.deep.models, "mlp": {"hidden": [8], "dropout": 0.1}},
        ),
        protocol=dataclasses.replace(config.protocol, n_folds=4, n_repeats=1),
    )
    folds = list(protocol_folds(add_training_rul(fleet(units=20), config.rul_cap), config))
    predictions, metrics = evaluate_fold(folds[0], config, models=("mlp",))
    assert set(predictions["model"]) == {"mlp"} and set(predictions["feature_mode"]) == {"window"}
    assert set(predictions["target"]) == {"piecewise"} and len(metrics) == 1
    assert {"unit_id", "fold", "repeat", "cutoff_cycle", "true_rul", "predicted_rul"} <= set(
        predictions
    )
    with pytest.raises(ValueError, match="Unknown models"):
        evaluate_fold(folds[0], config, models=("transformer",))
