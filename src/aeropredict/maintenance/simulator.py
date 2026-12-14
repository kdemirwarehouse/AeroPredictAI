"""Cycle-by-cycle maintenance simulation, cost accounting, and leak-free thresholds (ADR 020).

Engine ``i`` has lifetime ``N_i`` (its last training cycle, true RUL 0). A policy sees cycles 1
to ``c`` at the end of cycle ``c`` and may commit to a maintenance cycle ``m``; the simulator
enforces ``m >= c + L``. Maintenance is planned if ``m <= N_i - 1`` (cost ``C_p``, ``m`` cycles
worked, ``N_i - m`` cycles of life wasted); otherwise the engine fails at ``N_i`` (cost
``C_f``, ``N_i`` cycles worked). The main metric is the long-run cost per cycle, total cost over
total cycles worked.

Thresholds (``T`` of P1, ``tau`` of P2 and P3) are chosen by cross-fitting: for the engines of a
target fold, only the engines of the other folds are used, never the target's predictions,
lifetimes, calibration labels, or outcomes. NumPy and pandas only: no torch.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aeropredict.evaluation.conformal import Calibration, make_calibration, predict_bounds
from aeropredict.maintenance.policies import (
    LEAD,
    FixedInterval,
    History,
    IntervalWithWarning,
    Oracle,
    Policy,
    warning_run_end,
)

# Grids are ordered from the earliest maintenance to the latest, so the first minimum of the
# cost is the tie rule of ADR 020 (smaller T, larger tau).
T_GRID = tuple(range(100, 361, 5))
TAU_GRID = tuple(range(100, -1, -2))
RATIOS = (2, 5, 10, 20, 50)
MAIN_RATIO = 10
MODELS = ("gru", "xgboost")
INTERVAL_METHOD = "m4_normalized"  # ADR 016
INTERVAL_LEVEL = 0.9
PLANNED_COST = 1.0


@dataclass(frozen=True)
class CostModel:
    """Cost of one planned maintenance and of one failure."""

    planned: float = PLANNED_COST
    failure: float = 10.0

    def __post_init__(self) -> None:
        if not 0 < self.planned <= self.failure:
            raise ValueError("Need 0 < planned cost <= failure cost")

    @classmethod
    def from_ratio(cls, ratio: float) -> "CostModel":
        """``C_p = 1`` and ``C_f = ratio``."""
        return cls(PLANNED_COST, float(ratio))

    @property
    def ratio(self) -> float:
        """``C_f / C_p``."""
        return self.failure / self.planned


@dataclass(frozen=True)
class EngineRun:
    """One engine's whole life as the cache holds it: one value per cycle 1 to ``lifetime``."""

    unit_id: int
    lifetime: int
    prediction: NDArray[np.float64]
    lower: NDArray[np.float64] | None = None
    warning: NDArray[np.bool_] | None = None
    fold: int = -1

    def __post_init__(self) -> None:
        n = self.lifetime
        if len(self.prediction) != n:
            raise ValueError("prediction needs one value per cycle")
        # NaN bounds never trigger a P3 rule, so forgetting them fails loudly in the results.
        lower = np.full(n, np.nan) if self.lower is None else np.asarray(self.lower, float)
        warning = np.zeros(n, bool) if self.warning is None else np.asarray(self.warning, bool)
        if len(lower) != n or len(warning) != n:
            raise ValueError("lower and warning need one value per cycle")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "warning", warning)


@dataclass(frozen=True)
class Decision:
    """The cycle at which a policy decided and the maintenance cycle it committed to."""

    cycle: int
    maintenance: int


@dataclass(frozen=True)
class Score:
    """Per-engine accounting (arrays); ``maintenance == 0`` means no decision."""

    planned: NDArray[np.bool_]
    cost: NDArray[np.float64]
    cycles: NDArray[np.int64]
    wasted: NDArray[np.int64]


def first_decision(policy: Policy, run: EngineRun, lead: int = LEAD) -> Decision | None:
    """Ask ``policy`` at the end of every cycle with the history so far; stop at the first answer.

    Cycles 1 to ``N`` are queried. The maintenance cycle is never earlier than ``c + lead``.
    """
    prediction, lower, warning = run.prediction, run.lower, run.warning
    for cycle in range(1, run.lifetime + 1):
        answer = policy.decide(History(prediction[:cycle], lower[:cycle], warning[:cycle]))
        if answer is not None:
            return Decision(cycle, max(int(answer), cycle + lead))
    return None


def score_maintenance(
    maintenance: NDArray[np.integer] | int,
    lifetime: NDArray[np.integer] | int,
    costs: CostModel,
) -> Score:
    """Cost, cycles worked, and wasted life from maintenance cycles (0 = none) and lifetimes."""
    maintenance, lifetime = np.broadcast_arrays(
        np.asarray(maintenance, dtype=np.int64), np.asarray(lifetime, dtype=np.int64)
    )
    planned = (maintenance >= 1) & (maintenance <= lifetime - 1)
    return Score(
        planned,
        np.where(planned, costs.planned, costs.failure),
        np.where(planned, maintenance, lifetime),
        np.where(planned, lifetime - maintenance, 0),
    )


def cost_per_cycle(score: Score) -> float:
    """Long-run cost per cycle: total cost over total cycles worked (NaN with no engines)."""
    cycles = float(np.sum(score.cycles))
    return float(np.sum(score.cost)) / cycles if cycles > 0 else float("nan")


@dataclass(frozen=True)
class EngineOutcome:
    """The result of simulating one engine under one policy."""

    decision_cycle: int
    maintenance_cycle: int
    planned: bool
    cost: float
    cycles: int
    wasted: int


def simulate_engine(
    policy: Policy, run: EngineRun, costs: CostModel, lead: int = LEAD
) -> EngineOutcome:
    """Run one engine through one policy and account for its outcome."""
    decision = first_decision(policy, run, lead)
    decided, maintenance = (0, 0) if decision is None else (decision.cycle, decision.maintenance)
    score = score_maintenance(maintenance, run.lifetime, costs)
    return EngineOutcome(
        decided,
        maintenance,
        bool(score.planned),
        float(score.cost),
        int(score.cycles),
        int(score.wasted),
    )


def maintenance_matrix(
    runs: Sequence[EngineRun],
    factory: Callable[[Any], Policy],
    params: Sequence[Any],
    lead: int = LEAD,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Decision cycles and maintenance cycles (0 = none) of every engine for every parameter.

    Shapes are ``(engines, params)``. Decisions do not depend on the costs, so one matrix
    serves every cost ratio.
    """
    decided = np.zeros((len(runs), len(params)), dtype=np.int64)
    maintenance = np.zeros_like(decided)
    for column, value in enumerate(params):
        policy = factory(value)
        for row, run in enumerate(runs):
            decision = first_decision(policy, run, lead)
            if decision is not None:
                decided[row, column], maintenance[row, column] = (
                    decision.cycle,
                    decision.maintenance,
                )
    return decided, maintenance


def select_index(maintenance: NDArray, lifetime: NDArray, costs: CostModel) -> int:
    """Column of ``maintenance`` (engines x params) with the lowest cost per cycle.

    The first minimum wins, which is the earliest maintenance when the columns are ordered
    from early to late (``T_GRID`` and ``TAU_GRID``).
    """
    score = score_maintenance(maintenance, np.asarray(lifetime)[:, None], costs)
    per_cycle = score.cost.sum(axis=0) / score.cycles.sum(axis=0)
    return int(np.argmin(per_cycle))


def column_cost(maintenance: NDArray, lifetime: NDArray, costs: CostModel, column: int) -> float:
    """Cost per cycle of one column of a maintenance matrix."""
    return cost_per_cycle(score_maintenance(maintenance[:, column], lifetime, costs))


# --- cycle tables, calibration, and runs -------------------------------------------------------

REQUIRED_COLUMNS = ("fold", "unit_id", "cycle", "lifetime", "true_rul", "is_cutoff", "ae_warning")


def prepare_cycle_table(table: pd.DataFrame, models: Sequence[str] = MODELS) -> pd.DataFrame:
    """Sort a cycle table by engine and cycle and check that every engine is complete.

    Each engine must have cycles 1 to its lifetime exactly once, with ``true_rul`` equal to
    ``lifetime - cycle``, and engine ids must be unique across folds.
    """
    missing = [c for c in (*REQUIRED_COLUMNS, *(f"pred_{m}" for m in models)) if c not in table]
    if missing:
        raise ValueError(f"Cycle table lacks columns {missing}")
    ordered = table.sort_values(["unit_id", "cycle"], kind="stable").reset_index(drop=True)
    grouped = ordered.groupby("unit_id", sort=True)
    if (grouped["cycle"].transform("count") != ordered["lifetime"]).any():
        raise ValueError("An engine does not have one row per cycle up to its lifetime")
    if (ordered["cycle"] != grouped.cumcount() + 1).any():
        raise ValueError("Cycles of an engine are not 1, 2, 3, ...")
    if (ordered["true_rul"] != ordered["lifetime"] - ordered["cycle"]).any():
        raise ValueError("true_rul is not lifetime - cycle")
    if (grouped["fold"].nunique() != 1).any():
        raise ValueError("An engine appears in more than one fold")
    return ordered


def calibration_from(table: pd.DataFrame, model: str, exclude: set[int]) -> Calibration:
    """M4 calibration residuals from the protocol cutoffs of the folds not in ``exclude``.

    Residuals use the cached estimates at the cutoff rows with true RUL up to 150 (ADR 016),
    with equal weight per engine. The excluded folds contribute nothing, not even their labels.
    """
    rows = table[table["is_cutoff"].to_numpy(bool) & ~table["fold"].isin(sorted(exclude))]
    if rows.empty:
        raise ValueError("No calibration cutoffs left after excluding folds")
    return make_calibration(
        rows[f"pred_{model}"].to_numpy(), rows["true_rul"].to_numpy(), rows["unit_id"].to_numpy()
    )


def lower_bounds(prediction: NDArray, calibration: Calibration) -> NDArray[np.float64]:
    """Lower bound of the M4 90% interval for each estimate (a function of the estimate only)."""
    return predict_bounds(calibration, INTERVAL_METHOD, INTERVAL_LEVEL, prediction)[0]


def table_runs(
    table: pd.DataFrame, model: str, lower: NDArray | None = None, warning: bool = True
) -> list[EngineRun]:
    """Engines of a prepared cycle table; ``lower`` is aligned with the table rows."""
    units = table["unit_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    ends = np.r_[starts[1:], len(units)]
    prediction = table[f"pred_{model}"].to_numpy(dtype=float)
    warned = table["ae_warning"].to_numpy(dtype=bool) if warning else None
    folds = table["fold"].to_numpy()
    return [
        EngineRun(
            int(units[a]),
            int(b - a),
            prediction[a:b],
            None if lower is None else np.asarray(lower, float)[a:b],
            None if warned is None else warned[a:b],
            int(folds[a]),
        )
        for a, b in zip(starts, ends, strict=True)
    ]


def lifetimes(runs: Sequence[EngineRun]) -> NDArray[np.int64]:
    """Lifetimes of ``runs``."""
    return np.array([run.lifetime for run in runs], dtype=np.int64)


# --- outcomes and selections -------------------------------------------------------------------

OUTCOME_COLUMNS = (
    "scenario",
    "model",
    "ratio",
    "policy",
    "fold",
    "unit_id",
    "lifetime",
    "decision_cycle",
    "maintenance_cycle",
    "planned",
    "cost",
    "cycles",
    "wasted",
    "tau",
    "interval",
    "fallback",
)


def outcome_frame(
    scenario: str,
    model: str,
    costs: CostModel,
    policy: str,
    runs: Sequence[EngineRun],
    decided: NDArray,
    maintenance: NDArray,
    tau: float | None = None,
    interval: float | None = None,
    fallback: NDArray | None = None,
) -> pd.DataFrame:
    """One row per engine for one scenario, model, cost ratio, and policy."""
    score = score_maintenance(maintenance, lifetimes(runs), costs)
    return pd.DataFrame(
        {
            "scenario": scenario,
            "model": model,
            "ratio": costs.ratio,
            "policy": policy,
            "fold": [run.fold for run in runs],
            "unit_id": [run.unit_id for run in runs],
            "lifetime": lifetimes(runs),
            "decision_cycle": np.asarray(decided, dtype=np.int64),
            "maintenance_cycle": np.asarray(maintenance, dtype=np.int64),
            "planned": score.planned,
            "cost": score.cost,
            "cycles": score.cycles,
            "wasted": score.wasted,
            "tau": np.nan if tau is None else float(tau),
            "interval": np.nan if interval is None else float(interval),
            "fallback": np.zeros(len(runs), bool) if fallback is None else fallback,
        }
    )[list(OUTCOME_COLUMNS)]


def reference_outcomes(
    scenario: str, model: str, costs: CostModel, runs: Sequence[EngineRun], lead: int = LEAD
) -> list[pd.DataFrame]:
    """P0 (reactive) and P5 (oracle) outcomes; neither has a threshold."""
    zeros = np.zeros(len(runs), dtype=np.int64)
    oracle = [first_decision(Oracle(run.lifetime, lead), run, lead) for run in runs]
    return [
        outcome_frame(scenario, model, costs, "P0", runs, zeros, zeros),
        outcome_frame(
            scenario,
            model,
            costs,
            "P5",
            runs,
            np.array([d.cycle if d else 0 for d in oracle]),
            np.array([d.maintenance if d else 0 for d in oracle]),
        ),
    ]


def warned_outcomes(
    scenario: str,
    model: str,
    costs: CostModel,
    runs: Sequence[EngineRun],
    tau: float,
    interval: int,
    lead: int = LEAD,
) -> pd.DataFrame:
    """P4 outcomes of ``runs`` (they carry lower bounds and warnings) for one ``tau`` and ``T``."""
    policy = IntervalWithWarning(float(tau), int(interval), lead)
    decisions = [first_decision(policy, run, lead) for run in runs]
    decided = np.array([d.cycle if d else 0 for d in decisions])
    ends = [warning_run_end(run.warning) for run in runs]
    fallback = np.array([e is not None and d == e for d, e in zip(decided, ends, strict=True)])
    return outcome_frame(
        scenario,
        model,
        costs,
        "P4",
        runs,
        decided,
        np.array([d.maintenance if d else 0 for d in decisions]),
        tau=tau,
        interval=interval,
        fallback=fallback,
    )


def _selection_row(
    scenario: str, model: str, costs: CostModel, policy: str, fold: int, **values: Any
) -> dict:
    return {
        "scenario": scenario,
        "model": model,
        "ratio": costs.ratio,
        "policy": policy,
        "fold": fold,
        **values,
    }


@dataclass
class FoldMatrices:
    """Decision matrices of the engines of one fold over the threshold grids."""

    runs: list[EngineRun]
    p1: tuple[NDArray, NDArray]
    p2: tuple[NDArray, NDArray]
    life: NDArray


def _first_below_matrix(
    signals: Sequence[NDArray], lead: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """First threshold crossings over TAU_GRID and the corresponding maintenance cycles."""
    thresholds = np.asarray(TAU_GRID)
    decided = np.zeros((len(signals), len(thresholds)), dtype=np.int64)
    for row, signal in enumerate(signals):
        crossed = np.asarray(signal)[:, None] <= thresholds
        if len(signal):
            decided[row] = np.where(crossed.any(axis=0), crossed.argmax(axis=0) + 1, 0)
    return decided, np.where(decided > 0, decided + lead, 0)


def _grid_matrices(runs: Sequence[EngineRun], lead: int) -> FoldMatrices:
    """P1 and P2 matrices (they need no interval)."""
    return FoldMatrices(
        list(runs),
        maintenance_matrix(runs, lambda t: FixedInterval(int(t)), T_GRID, lead),
        _first_below_matrix([run.prediction for run in runs], lead),
        lifetimes(runs),
    )


def _p3_matrix(runs: Sequence[EngineRun], lead: int) -> tuple[NDArray, NDArray]:
    return _first_below_matrix([run.lower for run in runs], lead)


def _fold_runs(table: pd.DataFrame, model: str, fold: int, exclude: set[int]) -> list[EngineRun]:
    """Runs of one fold with M4 lower bounds calibrated on the folds not in ``exclude``."""
    rows = table[table["fold"] == fold]
    calibration = calibration_from(table, model, exclude)
    return table_runs(rows, model, lower_bounds(rows[f"pred_{model}"].to_numpy(), calibration))


GRIDS = {"P1": T_GRID, "P2": TAU_GRID, "P3": TAU_GRID}
PARAMETER_KEY = {"P1": "interval", "P2": "tau", "P3": "tau"}


def _apply_thresholds(
    scenario: str,
    model: str,
    costs: CostModel,
    fold: int,
    runs: Sequence[EngineRun],
    targets: dict[str, tuple[NDArray, NDArray]],
    pools: dict[str, NDArray],
    life: NDArray,
    lead: int,
    include_interval_outcome: bool = True,
) -> tuple[list[pd.DataFrame], list[dict]]:
    """Choose P1, P2, and P3 thresholds on the selection ``pools`` and apply them to ``runs``.

    ``targets`` are the (decision, maintenance) matrices of the target engines over the grids
    and ``pools`` the maintenance matrices of the selection engines (lifetimes ``life``). P4
    reuses P3's ``tau`` and P1's ``T``; P0 and P5 need no threshold.
    """
    frames: list[pd.DataFrame] = []
    selections: list[dict] = []
    chosen = {policy: select_index(pools[policy], life, costs) for policy in GRIDS}
    for policy, index in chosen.items():
        if policy == "P3" and not include_interval_outcome:
            continue
        value = GRIDS[policy][index]
        frames.append(
            outcome_frame(
                scenario,
                model,
                costs,
                policy,
                runs,
                targets[policy][0][:, index],
                targets[policy][1][:, index],
                **{PARAMETER_KEY[policy]: value},
            )
        )
        selections.append(
            _selection_row(
                scenario,
                model,
                costs,
                policy,
                fold,
                parameter=value,
                selection_cost_per_cycle=column_cost(pools[policy], life, costs, index),
                selection_engines=len(life),
                target_engines=len(runs),
            )
        )
    tau, interval = TAU_GRID[chosen["P3"]], T_GRID[chosen["P1"]]
    frames.append(warned_outcomes(scenario, model, costs, runs, tau, interval, lead))
    selections.append(
        _selection_row(
            scenario,
            model,
            costs,
            "P4",
            fold,
            parameter=tau,
            interval=interval,
            selection_engines=len(life),
            target_engines=len(runs),
        )
    )
    frames.extend(reference_outcomes(scenario, model, costs, runs, lead))
    return frames, selections


def crossfit_s1(
    table: pd.DataFrame,
    model: str,
    ratios: Sequence[float] = RATIOS,
    lead: int = LEAD,
    scenario: str = "S1",
    *,
    include_interval_outcome: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """S1: every fold is a target once; its thresholds come from the other folds only.

    Returns ``(outcomes, selections)``. P3 intervals of a selection-fold engine ``j`` (used for
    target ``f``) are calibrated on the cutoffs of the folds other than ``j`` and ``f``; the
    target engines' own intervals use the other folds. P4 reuses P3's ``tau`` and P1's ``T``.
    ADR 022 excludes standalone P3 outcomes while retaining its threshold selection for P4.
    """
    folds = sorted(int(f) for f in table["fold"].unique())
    if len(folds) < 3:
        raise ValueError("Cross-fitting needs at least three folds")
    plain = {j: _grid_matrices(table_runs(table[table["fold"] == j], model), lead) for j in folds}
    inner = {
        (f, j): _p3_matrix(_fold_runs(table, model, j, {j, f}), lead)
        for f in folds
        for j in folds
        if j != f
    }
    outer_runs = {f: _fold_runs(table, model, f, {f}) for f in folds}
    outer = {f: _p3_matrix(outer_runs[f], lead) for f in folds} if include_interval_outcome else {}
    frames: list[pd.DataFrame] = []
    selections: list[dict] = []
    for ratio in ratios:
        costs = CostModel.from_ratio(ratio)
        for f in folds:
            others = [j for j in folds if j != f]
            pools = {
                "P1": np.vstack([plain[j].p1[1] for j in others]),
                "P2": np.vstack([plain[j].p2[1] for j in others]),
                "P3": np.vstack([inner[(f, j)][1] for j in others]),
            }
            targets = {"P1": plain[f].p1, "P2": plain[f].p2}
            if include_interval_outcome:
                targets["P3"] = outer[f]
            new_frames, new_selections = _apply_thresholds(
                scenario,
                model,
                costs,
                f,
                outer_runs[f],
                targets,
                pools,
                np.concatenate([plain[j].life for j in others]),
                lead,
                include_interval_outcome,
            )
            frames.extend(new_frames)
            selections.extend(new_selections)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(selections)


def transfer_s2(
    source: pd.DataFrame,
    target: pd.DataFrame,
    model: str,
    ratios: Sequence[float] = RATIOS,
    lead: int = LEAD,
    scenario: str = "S2",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """S2: thresholds from all source folds (FD001 OOF), applied unchanged to the target engines.

    The selection engines are all source engines; the P3 interval of a source engine in fold
    ``j`` is calibrated on the other source folds, and the target intervals use the calibration
    of all source folds. Nothing about the target enters any choice.
    """
    folds = sorted(int(f) for f in source["fold"].unique())
    plain = {j: _grid_matrices(table_runs(source[source["fold"] == j], model), lead) for j in folds}
    p3_source = {j: _p3_matrix(_fold_runs(source, model, j, {j}), lead) for j in folds}
    pools = {
        "P1": np.vstack([plain[j].p1[1] for j in folds]),
        "P2": np.vstack([plain[j].p2[1] for j in folds]),
        "P3": np.vstack([p3_source[j][1] for j in folds]),
    }
    life = np.concatenate([plain[j].life for j in folds])
    calibration = calibration_from(source, model, set())
    runs = table_runs(target, model, lower_bounds(target[f"pred_{model}"].to_numpy(), calibration))
    grid = _grid_matrices(runs, lead)
    targets = {"P1": grid.p1, "P2": grid.p2, "P3": _p3_matrix(runs, lead)}
    frames: list[pd.DataFrame] = []
    selections: list[dict] = []
    for ratio in ratios:
        new_frames, new_selections = _apply_thresholds(
            scenario, model, CostModel.from_ratio(ratio), -1, runs, targets, pools, life, lead
        )
        frames.extend(new_frames)
        selections.extend(new_selections)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(selections)


__all__ = [
    "MAIN_RATIO",
    "MODELS",
    "RATIOS",
    "TAU_GRID",
    "T_GRID",
    "CostModel",
    "EngineRun",
    "crossfit_s1",
    "transfer_s2",
]
