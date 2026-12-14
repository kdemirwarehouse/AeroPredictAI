"""Exercise the ADR 023 consumer contract on synthetic engine histories."""

import json
import re
import subprocess
import sys
from dataclasses import replace
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from jsonschema import Draft202012Validator

from aeropredict.explain.decision_study import counterfactual, jaccard, select_cases
from aeropredict.explain.decisions import DecisionContext, build_explanation, explanation_schema
from aeropredict.robustness.checks import CHECKS

CONTEXT = DecisionContext(
    "FD001", 8, 40, "gru", 1, "point_estimate", 19.26, 20, (10, 28), 50, False
)
SOURCES = {
    key: "synthetic fixture"
    for key in (
        "identity",
        "decision",
        "predicted_rul",
        "threshold",
        "m4_interval",
        "maintenance_cycle",
        "fallback",
        "fault",
        "shap",
        "trend",
        "autoencoder",
        "sensor_checks",
        "confidence",
    )
}
CONTRIBUTIONS = {"sensor_11": -5.0, "sensor_2": -5.0, "sensor_12": -3.0, "sensor_4": 1.0}
SIGMA = pd.Series({sensor: 10 for sensor in CONTRIBUTIONS})
CLEAN = {check: [] for check in CHECKS}


@pytest.fixture
def observations():
    """Known, distinct linear trends extending beyond the decision."""
    cycle = np.arange(1, 48)
    return pd.DataFrame(
        {
            "unit_id": 8,
            "cycle": cycle,
            "sensor_11": 50 - cycle * 5,
            "sensor_2": cycle,
            "sensor_12": cycle * 2,
            "sensor_4": 20,
        }
    )


@pytest.mark.parametrize(
    ("context", "checks"),
    [
        (CONTEXT, CLEAN),
        (
            replace(
                CONTEXT,
                subset="FD003",
                fold=None,
                kind="warning_fallback",
                ae_warning=True,
                warning_streak=5,
                fixed_interval=130,
                maintenance_cycle=130,
            ),
            CLEAN,
        ),
        (
            replace(
                CONTEXT,
                kind="sensor_fault",
                maintenance_cycle=None,
                ae_warning=None,
                fault_sensor=11,
                fault_steps=15,
            ),
            CLEAN | {"zero": [11]},
        ),
    ],
)
def test_schema_and_exact_template_numbers(observations, context, checks):
    schema = explanation_schema()
    Draft202012Validator.check_schema(schema)
    record = build_explanation(context, observations, CONTRIBUTIONS, SIGMA, checks, SOURCES)
    decoded = json.loads(json.dumps(record, allow_nan=False))
    Draft202012Validator(schema).validate(decoded)
    assert [driver["sensor"] for driver in decoded["drivers"]] == [2, 11, 12]
    assert decoded["counter_evidence"]["sensor"] == 4

    def numbers(values):
        return sorted(Decimal(str(value)) for value in values)

    expected = [decoded["cycle"], decoded["predicted_rul"]]
    if context.kind == "point_estimate":
        expected.append(decoded["threshold"]["value"])
    elif context.kind == "warning_fallback":
        expected.extend([*decoded["fallback"].values(), decoded["maintenance_cycle"]])
    else:
        expected.extend([decoded["fault"]["sensor"], decoded["fault"]["cycles"]])
    for sensor in [*decoded["drivers"], decoded["counter_evidence"]]:
        expected.extend([sensor["sensor"], sensor["trend_sigma"], sensor["observed_cycles"]])
    for content in decoded["text"].values():
        actual = re.findall(r"[+-]?\d+(?:\.\d+)?", content)
        assert numbers(actual) == numbers(expected)


def test_future_and_other_engines_leave_explanation_unchanged(observations):
    record = build_explanation(CONTEXT, observations, CONTRIBUTIONS, SIGMA, CLEAN, SOURCES)
    changed = observations.copy()
    changed.loc[changed["cycle"] > CONTEXT.cycle, list(CONTRIBUTIONS)] = 999999
    other_engine = changed.assign(unit_id=9)
    assert record == build_explanation(
        CONTEXT, pd.concat([other_engine, changed]), CONTRIBUTIONS, SIGMA, CLEAN, SOURCES
    )
    assert record["drivers"][1]["trend_sigma"] == -14.5


@pytest.mark.parametrize(
    ("warning", "checks", "reasons"),
    [
        (False, CLEAN, []),
        (True, CLEAN, ["ae_warning"]),
        (False, CLEAN | {"zero": [11]}, ["zero"]),
        (True, CLEAN | {"repeat": [2], "range": [12]}, ["ae_warning", "repeat", "range"]),
        (None, None, ["ae_unavailable", "checks_unavailable"]),
    ],
)
def test_confidence(observations, warning, checks, reasons):
    context = replace(CONTEXT, ae_warning=warning)
    record = build_explanation(context, observations, CONTRIBUTIONS, SIGMA, checks, SOURCES)
    assert record["confidence"] == {"level": "low" if reasons else "normal", "reasons": reasons}
    assert ("düşük güven" in record["text"]["tr"]) is bool(reasons)


def test_early_cycle_and_missing_signed_evidence(observations):
    context = replace(CONTEXT, cycle=1)
    record = build_explanation(context, observations, {"sensor_2": -1}, SIGMA, CLEAN, SOURCES)
    assert record["drivers"] == [
        {"sensor": 2, "shap_rul_cycles": -1, "trend_sigma": None, "observed_cycles": 1}
    ]
    assert record["counter_evidence"] is None
    assert (
        build_explanation(context, observations, {"sensor_2": 0}, SIGMA, CLEAN, SOURCES)["drivers"]
        == []
    )


def test_basic_package_and_explanation_import_without_shap():
    code = """
import sys
sys.modules["shap"] = None
sys.modules["torch"] = None
import aeropredict
from aeropredict.explain.decisions import explanation_schema
assert explanation_schema()["properties"]["schema_version"]["const"] == "1.0.0"
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_counterfactual_is_paired_and_requires_a_strict_crossing(observations):
    prefix = observations.loc[observations["cycle"].le(40)]
    sensors = list(CONTRIBUTIONS)
    means = pd.Series(20.0, index=sensors)
    original = prefix.copy()

    def predict(variants, endpoints):
        assert len(endpoints) == 21
        assert variants["cycle"].max() == 40
        for _, alternative in variants.groupby("unit_id"):
            np.testing.assert_array_equal(
                alternative[sensors].head(10).to_numpy(), prefix[sensors].head(10).to_numpy()
            )
            selected = [
                name for name in sensors if alternative[name].tail(30).eq(means[name]).all()
            ]
            assert "sensor_4" in selected
            assert len(selected) in (1, 2)
        assert variants.loc[endpoints[0], "sensor_2"] == 20
        return np.array([20.0, 20.0, *([20.01] * 19)])

    result = counterfactual(
        prefix, sensors, ["sensor_2"], means, 20.0, predict, np.random.default_rng(42)
    )
    assert result == {"targeted_prediction": 20.0, "targeted_delayed": False, "random_delayed": 19}
    pd.testing.assert_frame_equal(prefix, original)
    assert (
        counterfactual(prefix, sensors, [], means, 20.0, predict, np.random.default_rng(42)) is None
    )


def test_overlap_and_preregistered_case_selection():
    assert jaccard([1, 2, 3], [2, 3, 4]) == 0.5
    assert jaccard([1], []) == 0
    assert jaccard([], []) is None
    s1 = pd.DataFrame(
        {
            "unit_id": [9, 5, 2, 1],
            "lifetime": [130, 150, 150, 200],
            "decision_cycle": [0, 145, 155, 160],
        }
    )
    s2 = pd.DataFrame(
        {"unit_id": [9, 3, 8], "lifetime": [180, 240, 190], "fallback": [True, True, False]}
    )
    assert select_cases(s1, s2) == {
        "near_median_decision": 2,
        "shortest_life": 9,
        "warning_fallback": 3,
        "zero_fault": 2,
    }
