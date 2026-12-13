"""Maintenance report and figures (ADR 020) on synthetic cycle tables."""

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from aeropredict.maintenance import figures  # noqa: E402
from aeropredict.maintenance.analysis import summarize  # noqa: E402
from aeropredict.maintenance.report import results_markdown  # noqa: E402
from aeropredict.maintenance.simulator import crossfit_s1, transfer_s2  # noqa: E402
from tests.test_maintenance import synthetic_table  # noqa: E402

RATIOS = (2, 10)


@pytest.fixture(scope="module")
def synthetic_results():
    source = synthetic_table(seed=6)
    target = synthetic_table(seed=7, folds=1, per_fold=8).assign(fold=-1)  # as the S2 cache
    outcomes, selections = [], []
    for model in ("gru", "xgboost"):
        for part in (
            crossfit_s1(source, model, RATIOS),
            transfer_s2(source, target, model, RATIOS),
        ):
            outcomes.append(part[0])
            selections.append(part[1])
    outcomes = pd.concat(outcomes, ignore_index=True)
    selections = pd.concat(selections, ignore_index=True)
    results = {
        "settings": {
            "lead": 10,
            "T_grid": [100, 360, 5],
            "tau_grid": [0, 100, 2],
            "warning_run": 5,
            "resamples": 100,
            "seed": 42,
        },
        "scenarios": summarize(outcomes, resamples=100),
        "clusters": {},
        "cache": {},
        "skipped": {},
        "timings": {"total": 1.0},
    }
    return results, outcomes, selections, {"S1": source, "S2": target}


def test_markdown_has_every_policy_and_scenario(synthetic_results):
    results, _, selections, _ = synthetic_results
    text = results_markdown(results, selections)
    for expected in (
        "## S1 (30 engines)",
        "## S2 (8 engines)",
        "P5 oracle",
        "P4 interval + warning",
    ):
        assert expected in text
    assert "sensitivity to C_f / C_p, gru" in text


def test_example_engine_is_the_median_lifetime_engine(synthetic_results):
    _, outcomes, _, tables = synthetic_results
    table = tables["S1"]
    unit = figures.example_engine("S1", outcomes, table)
    life = table.groupby("unit_id")["lifetime"].first()
    gap = (life - life.median()).abs()
    assert unit == int(gap[gap == gap.min()].index.min())


def test_figures_render(synthetic_results):
    results, outcomes, selections, tables = synthetic_results
    key = "10"
    for figure in (
        figures.cost_by_policy(results, key),
        figures.ratio_curves(results),
        figures.failure_share(results, key),
        figures.timeline(outcomes, selections, tables, tables["S1"]),
    ):
        assert len(figure.axes) >= 2
        figures.plt.close(figure)
