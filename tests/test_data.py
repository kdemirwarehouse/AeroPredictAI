from pathlib import Path

import pandas as pd
import pytest

from aeropredict.data.ingestion import COLUMNS, load_observations, load_terminal_labels
from aeropredict.data.preprocessing import (
    add_training_rul,
    attach_terminal_labels,
    terminal_observations,
)
from aeropredict.data.validation import validate_dataset


def test_loading_whitespace_and_positional_labels(tmp_path: Path) -> None:
    observations = tmp_path / "train_FD001.txt"
    observations.write_text("  1\t2 " + "   ".join(["3.5"] * 24) + "  \n")
    loaded = load_observations(observations)
    assert tuple(loaded.columns) == COLUMNS
    assert loaded.loc[0, "cycle"] == 2
    assert loaded.loc[0, "sensor_21"] == 3.5
    assert str(loaded["unit_id"].dtype) == "int64"

    labels = tmp_path / "RUL_FD001.txt"
    labels.write_text(" 12\n 99 \n")
    assert load_terminal_labels(labels).to_dict("records") == [
        {"unit_id": 1, "rul": 12},
        {"unit_id": 2, "rul": 99},
    ]
    observations.write_text("1 2 3\n")
    with pytest.raises(ValueError, match="expected 26 fields"):
        load_observations(observations)


def test_validation_detects_integrity_issues() -> None:
    values = [
        (unit, cycle, *([float(cycle)] * 24)) for unit in range(1, 101) for cycle in (1, 2, 3)
    ]
    train = pd.DataFrame(values, columns=COLUMNS)
    labels = pd.DataFrame({"unit_id": range(1, 101), "rul": 10})
    assert validate_dataset(train, train.copy(), labels, "FD001").errors == []

    test = train.copy()
    test.loc[1, "cycle"] = 3
    test.loc[4, "cycle"] = 1
    test.loc[6, "sensor_1"] = float("inf")
    test.loc[7, "sensor_2"] = float("nan")
    report = validate_dataset(train, test, labels.iloc[:-1], "FD001")
    assert report.splits["test"]["noncontinuous_engines"] == [1, 2]
    assert report.splits["test"]["out_of_order_engines"] == [1, 2]
    assert report.splits["test"]["infinite_values"] == 1
    assert report.splits["test"]["missing_values"] == 1
    assert any("duplicate" in error for error in report.errors)
    assert any("terminal labels" in error for error in report.errors)


def test_train_rul_and_test_endpoint_identity() -> None:
    frame = pd.DataFrame({"unit_id": [2, 1, 2, 1], "cycle": [4, 1, 1, 3]})
    labeled = add_training_rul(frame, 2)
    assert labeled["rul_linear"].tolist() == [0, 2, 3, 0]
    assert labeled["rul_piecewise"].tolist() == [0, 2, 2, 0]
    labels = pd.DataFrame({"unit_id": [2, 1], "rul": [7, 12]})
    matched = attach_terminal_labels(terminal_observations(frame), labels)
    assert matched["cycle"].tolist() == [3, 4]
    assert matched["rul"].tolist() == [12, 7]
    with pytest.raises(ValueError, match="different engine identifiers"):
        attach_terminal_labels(terminal_observations(frame), labels.iloc[:1])
