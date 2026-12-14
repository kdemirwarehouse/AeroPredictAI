"""Maintenance simulator (ADR 020): causality, the lead rule, the oracle, and leak-free selection."""

import numpy as np
import pandas as pd
import pytest

from aeropredict.maintenance.analysis import bootstrap_draws, summarize
from aeropredict.maintenance.cost_predictions import KEYS, add_cycle_column
from aeropredict.maintenance.policies import (
    LEAD,
    FixedInterval,
    History,
    IntervalLowerBound,
    IntervalWithWarning,
    Oracle,
    PointEstimate,
    Reactive,
    warning_run_end,
)
from aeropredict.maintenance.simulator import (
    T_GRID,
    TAU_GRID,
    CostModel,
    EngineRun,
    calibration_from,
    cost_per_cycle,
    crossfit_s1,
    first_decision,
    lower_bounds,
    prepare_cycle_table,
    score_maintenance,
    select_index,
    simulate_engine,
    transfer_s2,
)


def make_run(lifetime: int, seed: int = 0, noise: float = 6.0, unit: int = 1) -> EngineRun:
    """A synthetic engine: noisy estimates of the capped RUL, a lower bound, random warnings."""
    rng = np.random.default_rng(seed)
    true = np.arange(lifetime - 1, -1, -1)
    prediction = np.maximum(np.minimum(true, 125) + rng.normal(0, noise, lifetime), 0)
    return EngineRun(
        unit, lifetime, prediction, np.maximum(prediction - 12, 0), rng.random(lifetime) < 0.05
    )


class AtCycle:
    """Test policy: decide at the first cycle at or after ``start``."""

    name = "test"

    def __init__(self, start: int, lead: int = LEAD, early: int | None = None) -> None:
        self.start, self.lead, self.early = start, lead, early

    def decide(self, history: History) -> int | None:
        if history.cycle < self.start:
            return None
        return history.cycle + (self.lead if self.early is None else self.early)


class Spy:
    """Test policy that records the length of every history it is shown."""

    name = "spy"

    def __init__(self, stop: int) -> None:
        self.stop, self.seen = stop, []

    def decide(self, history: History) -> int | None:
        assert len(history.prediction) == len(history.lower) == len(history.warning)
        self.seen.append(history.cycle)
        return history.cycle + LEAD if history.cycle == self.stop else None


def all_policies(run: EngineRun):
    return [
        FixedInterval(150),
        PointEstimate(35.0),
        IntervalLowerBound(20.0),
        IntervalWithWarning(20.0, 150),
    ]


def test_policy_only_sees_the_past():
    run = make_run(120, seed=1)
    spy = Spy(stop=70)
    decision = first_decision(spy, run)
    assert spy.seen == list(range(1, 71))  # cycles 1..70, never anything later
    assert decision is not None
    assert (decision.cycle, decision.maintenance) == (70, 70 + LEAD)


@pytest.mark.parametrize("seed", range(4))
def test_decisions_do_not_depend_on_the_future(seed):
    run = make_run(200, seed=seed)
    rng = np.random.default_rng(100 + seed)
    for policy in all_policies(run):
        decision = first_decision(policy, run)
        assert decision is not None, policy
        d = decision.cycle
        # Scramble every value after the decision cycle.
        scrambled = EngineRun(
            run.unit_id,
            run.lifetime,
            np.r_[run.prediction[:d], rng.uniform(0, 300, run.lifetime - d)],
            np.r_[run.lower[:d], rng.uniform(0, 300, run.lifetime - d)],
            np.r_[run.warning[:d], rng.random(run.lifetime - d) < 0.5],
        )
        assert first_decision(policy, scrambled) == decision
        # The decision is already there on the prefix that ends at the decision cycle ...
        prefix = History(run.prediction[:d], run.lower[:d], run.warning[:d])
        assert policy.decide(prefix) is not None
        # ... and no earlier prefix produced one.
        for c in range(1, d):
            assert (
                policy.decide(History(run.prediction[:c], run.lower[:c], run.warning[:c])) is None
            )


def test_the_oracle_is_the_only_policy_that_uses_the_lifetime():
    run = make_run(150, seed=3)
    decision = first_decision(Oracle(150), run)
    assert (decision.cycle, decision.maintenance) == (150 - LEAD - 1, 149)


def test_reactive_policy_fails_every_engine():
    costs = CostModel.from_ratio(10)
    for seed, lifetime in enumerate((130, 200, 310)):
        outcome = simulate_engine(Reactive(), make_run(lifetime, seed), costs)
        assert not outcome.planned
        assert (outcome.cost, outcome.cycles, outcome.wasted) == (10.0, lifetime, 0)
        assert outcome.maintenance_cycle == 0


@pytest.mark.parametrize("ratio", [2, 5, 10, 20, 50])
def test_oracle_never_fails_and_is_cheapest(ratio):
    costs = CostModel.from_ratio(ratio)
    runs = [make_run(int(n), seed=i, unit=i) for i, n in enumerate(range(130, 340, 9))]
    totals = {}
    for name, factory in {
        "P0": lambda r: Reactive(),
        "P1": lambda r: FixedInterval(180),
        "P2": lambda r: PointEstimate(35.0),
        "P3": lambda r: IntervalLowerBound(20.0),
        "P4": lambda r: IntervalWithWarning(20.0, 180),
        "P5": lambda r: Oracle(r.lifetime),
    }.items():
        outcomes = [simulate_engine(factory(r), r, costs) for r in runs]
        score = score_maintenance(
            [o.maintenance_cycle for o in outcomes], [r.lifetime for r in runs], costs
        )
        totals[name] = (cost_per_cycle(score), int((~score.planned).sum()), score.wasted)
    assert totals["P5"][1] == 0
    assert (totals["P5"][2] == 1).all()
    assert totals["P0"][1] == len(runs)
    for name in ("P0", "P1", "P2", "P3", "P4"):
        assert totals["P5"][0] <= totals[name][0] + 1e-12, name


def test_lead_rule_decisions_after_lifetime_minus_lead_fail():
    costs = CostModel.from_ratio(10)
    run = make_run(100, seed=5)
    latest = 100 - LEAD - 1  # the last cycle at which a decision is still in time
    ok = simulate_engine(AtCycle(latest), run, costs)
    assert (ok.planned, ok.maintenance_cycle, ok.wasted, ok.cycles, ok.cost) == (
        True,
        99,
        1,
        99,
        1.0,
    )
    late = simulate_engine(AtCycle(latest + 1), run, costs)
    assert (late.planned, late.maintenance_cycle, late.wasted, late.cycles, late.cost) == (
        False,
        100,
        0,
        100,
        10.0,
    )
    # Another planning time moves the boundary with it.
    shorter = simulate_engine(AtCycle(100 - 5 - 1, lead=5), run, costs, lead=5)
    assert shorter.planned and shorter.maintenance_cycle == 99
    assert not simulate_engine(AtCycle(100 - 5, lead=5), run, costs, lead=5).planned


def test_a_policy_cannot_schedule_sooner_than_the_planning_time():
    run = make_run(100, seed=6)
    decision = first_decision(AtCycle(40, early=1), run)
    assert (decision.cycle, decision.maintenance) == (40, 40 + LEAD)


def test_fixed_interval_is_planned_only_before_failure():
    costs = CostModel.from_ratio(10)
    assert simulate_engine(FixedInterval(100), make_run(101), costs).planned
    assert not simulate_engine(FixedInterval(100), make_run(100), costs).planned
    assert not simulate_engine(FixedInterval(100), make_run(99), costs).planned


def test_cost_per_cycle_is_total_cost_over_total_cycles():
    costs = CostModel.from_ratio(10)
    score = score_maintenance([50, 0], [100, 200], costs)
    assert score.cost.tolist() == [1.0, 10.0]
    assert score.cycles.tolist() == [50, 200]
    assert cost_per_cycle(score) == pytest.approx(11 / 250)  # not the mean of the ratios


def test_warning_run_needs_five_consecutive_cycles():
    flags = np.zeros(30, bool)
    flags[[3, 4, 5, 6]] = True  # four in a row
    flags[[10, 11, 12, 13, 14]] = True  # five in a row, ending at cycle 15
    assert warning_run_end(flags) == 15
    assert warning_run_end(flags[:14]) is None
    assert warning_run_end(np.zeros(3, bool)) is None


def test_p4_falls_back_to_the_fixed_schedule_after_five_warned_cycles():
    n = 200
    high = np.full(n, 100.0)
    flags = np.zeros(n, bool)
    flags[39:43] = True  # four warned cycles: not enough
    flags[69:74] = True  # five warned cycles, the run ends at cycle 74
    run = EngineRun(1, n, high, high, flags)
    early = first_decision(IntervalWithWarning(10.0, 150), run)
    assert (early.cycle, early.maintenance) == (74, 150)  # follows P1 afterwards
    soon = first_decision(IntervalWithWarning(10.0, 30), run)
    assert soon.maintenance == 74 + LEAD  # the fixed schedule cannot be in the past
    # The P3 trigger of an earlier cycle stands; a trigger on the same cycle gives way.
    low = high.copy()
    low[59] = 0.0
    assert (
        first_decision(IntervalWithWarning(10.0, 150), EngineRun(1, n, high, low, flags)).cycle
        == 60
    )
    same = high.copy()
    same[73] = 0.0
    tied = first_decision(IntervalWithWarning(10.0, 150), EngineRun(1, n, high, same, flags))
    assert (tied.cycle, tied.maintenance) == (74, 150)


def test_m4_lower_bound_is_an_increasing_function_of_the_estimate():
    """ADR 020 known property: P3 with threshold tau equals P2 with a larger threshold."""
    table = synthetic_table(seed=2, noise=9.0)
    calibration = calibration_from(table, "gru", {0})
    estimates = np.linspace(0, 200, 400)
    lower = lower_bounds(estimates, calibration)
    assert (np.diff(lower) >= 0).all()
    run = make_run(250, seed=8, noise=10.0)
    bounded = EngineRun(1, 250, run.prediction, lower_bounds(run.prediction, calibration))
    threshold = 25.0
    where = np.flatnonzero(lower_bounds(estimates, calibration) <= threshold)
    equivalent = estimates[where[-1]]  # the largest estimate whose lower bound is <= threshold
    assert first_decision(IntervalLowerBound(threshold), bounded) == first_decision(
        PointEstimate(float(equivalent)), bounded
    )


def synthetic_table(
    seed: int = 1,
    folds: int = 5,
    per_fold: int = 6,
    noise: float = 8.0,
    fold_seeds: dict | None = None,
    fold_noise: dict | None = None,
) -> pd.DataFrame:
    """A cycle table of whole engines with noisy estimates of both models and five cutoffs.

    ``fold_seeds`` and ``fold_noise`` replace the data and the estimate noise of single folds.
    """
    fold_seeds, fold_noise = fold_seeds or {}, fold_noise or {}
    rows = []
    unit = 0
    for fold in range(folds):
        rng = np.random.default_rng(fold_seeds.get(fold, seed * 1000 + fold))
        spread = fold_noise.get(fold, noise)
        for _ in range(per_fold):
            unit += 1
            n = int(rng.integers(130, 260))
            true = np.arange(n - 1, -1, -1)
            capped = np.minimum(true, 125)
            cut = np.zeros(n, bool)
            cut[rng.choice(n, 5, replace=False)] = True
            rows.append(
                pd.DataFrame(
                    {
                        "fold": fold,
                        "unit_id": unit,
                        "cycle": np.arange(1, n + 1),
                        "lifetime": n,
                        "true_rul": true,
                        "is_cutoff": cut,
                        "pred_gru": np.maximum(capped + rng.normal(0, spread, n), 0),
                        "pred_xgboost": np.maximum(capped + rng.normal(0, spread * 1.3, n), 0),
                        "ae_warning": rng.random(n) < 0.01,
                    }
                )
            )
    return prepare_cycle_table(pd.concat(rows, ignore_index=True))


def selected(selections: pd.DataFrame, fold: int) -> pd.DataFrame:
    part = selections[selections["fold"] == fold].sort_values(["ratio", "policy"])
    return part[["ratio", "policy", "parameter", "interval"]].reset_index(drop=True)


@pytest.mark.parametrize("model, include_interval_outcome", [("gru", True), ("transformer", False)])
def test_threshold_selection_never_uses_the_target_fold(model, include_interval_outcome):
    base = synthetic_table(seed=1)
    # Fold 0 alone gets other lifetimes, cutoffs, and much noisier estimates (large residuals).
    changed = synthetic_table(seed=1, fold_seeds={0: 777}, fold_noise={0: 60.0})
    assert not base[base["fold"] == 0]["pred_gru"].equals(changed[changed["fold"] == 0]["pred_gru"])
    if model == "transformer":
        base = base.assign(pred_transformer=base["pred_gru"] * 0.8)
        changed = changed.assign(pred_transformer=changed["pred_gru"] * 0.8)
    _, first = crossfit_s1(
        base, model, ratios=(5, 10), include_interval_outcome=include_interval_outcome
    )
    _, second = crossfit_s1(
        changed, model, ratios=(5, 10), include_interval_outcome=include_interval_outcome
    )
    # Target fold 0: its predictions, lifetimes, calibration labels, and outcomes are different,
    # and the thresholds are identical.
    pd.testing.assert_frame_equal(selected(first, 0), selected(second, 0))
    # The other folds do see fold 0, so their thresholds move with it.
    assert any(not selected(first, f).equals(selected(second, f)) for f in (1, 2, 3, 4))


def test_adding_candidate_preserves_every_adr020_column():
    base = synthetic_table(folds=3, per_fold=1)
    new = base[KEYS].assign(pred_mlp=base["pred_gru"] * 0.8).iloc[::-1]
    extended = add_cycle_column(base, new, "mlp")
    pd.testing.assert_frame_equal(extended[base.columns], base)
    np.testing.assert_array_equal(extended["pred_mlp"], base["pred_gru"] * 0.8)
    with pytest.raises(ValueError, match="already exists"):
        add_cycle_column(extended, new, "mlp")


@pytest.mark.parametrize("lead", [5, 10, 20, 30])
def test_ranking_planning_time_matches_causal_simulator(lead):
    table = synthetic_table(seed=5, folds=3, per_fold=2)
    table["ae_warning"] = table["cycle"].between(70, 74) & table["unit_id"].eq(1)
    reference, _ = crossfit_s1(table, "gru", ratios=(10,), lead=lead)
    added = table.assign(pred_mlp=table["pred_gru"])
    ranking, choices = crossfit_s1(
        added, "mlp", ratios=(10,), lead=lead, include_interval_outcome=False
    )
    assert "P3" not in set(ranking["policy"])
    assert "P3" not in set(choices["policy"])
    pd.testing.assert_frame_equal(
        ranking.assign(model="gru"),
        reference[reference["policy"] != "P3"].reset_index(drop=True),
    )
    for row in ranking[ranking["policy"] == "P2"].itertuples():
        values = added.loc[added["unit_id"] == row.unit_id, "pred_mlp"].to_numpy()
        run = EngineRun(row.unit_id, row.lifetime, values)
        expected = simulate_engine(PointEstimate(row.tau, lead), run, CostModel(), lead)
        assert (row.decision_cycle, row.maintenance_cycle, row.planned) == (
            expected.decision_cycle,
            expected.maintenance_cycle,
            expected.planned,
        )


def test_transfer_thresholds_come_only_from_the_source():
    source = synthetic_table(seed=3)
    target_a = synthetic_table(seed=4, folds=1, per_fold=8)
    target_b = synthetic_table(seed=9, folds=1, per_fold=8, noise=30.0)
    _, first = transfer_s2(source, target_a, "gru", ratios=(10,))
    _, second = transfer_s2(source, target_b, "gru", ratios=(10,))
    key = ["policy", "parameter", "interval", "selection_cost_per_cycle"]
    pd.testing.assert_frame_equal(first[key], second[key])


def test_select_index_takes_the_earliest_maintenance_on_a_tie():
    matrix = np.tile(np.array([[100], [150]]), (1, 3))  # three identical candidates
    assert select_index(matrix, np.array([300, 300]), CostModel.from_ratio(10)) == 0


def test_the_grids_are_those_of_the_adr():
    assert T_GRID[0] == 100 and T_GRID[-1] == 360 and len(T_GRID) == 53
    assert TAU_GRID[0] == 100 and TAU_GRID[-1] == 0 and len(TAU_GRID) == 51


def test_cycle_table_must_hold_whole_engines():
    table = synthetic_table(seed=2)
    broken = table.drop(table.index[10])
    with pytest.raises(ValueError, match="one row per cycle"):
        prepare_cycle_table(broken)


def test_summary_references_and_paired_bootstrap():
    table = synthetic_table(seed=5)
    outcomes = []
    for model in ("gru", "xgboost"):
        part, _ = crossfit_s1(table, model, ratios=(10,))
        outcomes.append(part)
    summary = summarize(pd.concat(outcomes, ignore_index=True), resamples=200)
    cell = summary["S1"]["models"]["gru"]["10"]["policies"]
    assert summary["S1"]["engines"] == 30
    assert cell["P0"]["failure_rate"] == 1.0 and cell["P0"]["savings"] == pytest.approx(0.0)
    assert cell["P5"]["failures"] == 0 and cell["P5"]["savings"] == pytest.approx(1.0)
    assert cell["P5"]["cost_per_cycle"] <= min(cell[p]["cost_per_cycle"] for p in cell)
    low, high = cell["P2"]["cost_ci"]
    assert low <= cell["P2"]["cost_per_cycle"] <= high
    paired = summary["S1"]["models"]["gru"]["10"]["paired"]
    assert "P3:xgboost-gru" in paired and "P2-P1" in paired
    draws = bootstrap_draws(30, 50)
    assert (draws.sum(axis=1) == 30).all()
    assert np.array_equal(draws, bootstrap_draws(30, 50))
