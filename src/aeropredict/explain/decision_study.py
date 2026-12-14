"""Run ADR 023 on the saved simulator decisions and frozen predictors."""

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from aeropredict.config import DataConfig, TrainingConfig, load_data_config, project_root
from aeropredict.data.ingestion import raw_paths
from aeropredict.evaluation.conformal import Calibration, predict_bounds
from aeropredict.evaluation.cross_validation import Fold
from aeropredict.evaluation.transfer import load_training_frame
from aeropredict.explain.decision_models import (
    POINT_KEY,
    Attribution,
    CacheStats,
    FrozenModel,
    checkpoint,
    explain_points,
    load_frozen_model,
)
from aeropredict.explain.decisions import (
    WINDOW,
    DecisionContext,
    build_explanation,
    causal_history,
    ranked_sensors,
    sensor_number,
)
from aeropredict.explain.experiment import evaluation_folds, points_for
from aeropredict.explain.faithfulness import RANDOM_REPEATS
from aeropredict.explain.shap_values import BACKGROUND_SIZE, GRADIENT_DRAWS, SEED
from aeropredict.maintenance.policies import LEAD, WARNING_RUN, warning_run_end
from aeropredict.maintenance.predictions import CACHE_NAME, CHECK_TOLERANCE
from aeropredict.maintenance.simulator import (
    INTERVAL_LEVEL,
    INTERVAL_METHOD,
    MAIN_RATIO,
    calibration_from,
    prepare_cycle_table,
)
from aeropredict.robustness.checks import SensorRules
from aeropredict.robustness.faults import FAULT_STEPS, inject_engine
from aeropredict.robustness.windows import raw_windows

EXPLANATIONS = "decision_explanations.jsonl"
SUMMARY = "decision_explanations_summary"
OUTCOMES = "maintenance_outcomes.csv"
IMPORTANCE = "sensor_faults_importance.json"
SHIFT_SENSORS = (6, 7, 12, 15, 20, 21)
STABILITY_LAG = 3
BUDGET_MINUTES = 60.0


def jaccard(left: list, right: list) -> float | None:
    """Set overlap with an undefined empty union."""
    left_set, right_set = set(left), set(right)
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else None


def counterfactual(
    history: pd.DataFrame,
    sensors: list[str],
    drivers: list[str],
    means: pd.Series,
    threshold: float,
    predict: Callable[[pd.DataFrame, pd.Index], np.ndarray],
    rng: np.random.Generator,
) -> dict | None:
    """Compare targeted and random raw mean replacements at the same causal endpoint."""
    if not drivers:
        return None
    draws = [drivers] + [
        rng.choice(sensors, len(drivers), replace=False).tolist() for _ in range(RANDOM_REPEATS)
    ]
    variants = []
    for unit, selected in enumerate(draws, start=1):
        variant = history.assign(unit_id=unit)
        variant.loc[variant.index[-WINDOW:], selected] = means.loc[selected].to_numpy()
        variants.append(variant)
    alternatives = pd.concat(variants, ignore_index=True)
    endpoints = alternatives.groupby("unit_id", sort=False).tail(1).index
    predictions = predict(alternatives, endpoints)
    if not np.isfinite(predictions).all():
        raise ValueError("Counterfactual predictions must be finite")
    return {
        "targeted_prediction": float(predictions[0]),
        "targeted_delayed": bool(predictions[0] > threshold),
        "random_delayed": int((predictions[1:] > threshold).sum()),
    }


def select_cases(s1: pd.DataFrame, s2: pd.DataFrame) -> dict[str, int | None]:
    """Freeze card engine IDs by the registered lifetime and decision-cycle rules."""

    def closest(rows, column, center):
        if rows.empty:
            return None
        order = rows.assign(distance=rows[column].sub(center).abs())
        return int(order.sort_values(["distance", "unit_id"]).iloc[0]["unit_id"])

    median = s1["lifetime"].median()
    transfer = s2.loc[s2["fallback"]]
    return {
        "near_median_decision": closest(
            s1.loc[s1["decision_cycle"].gt(0)], "decision_cycle", median
        ),
        "shortest_life": closest(s1, "lifetime", s1["lifetime"].min()),
        "warning_fallback": closest(transfer, "lifetime", transfer["lifetime"].median()),
        "zero_fault": closest(s1, "lifetime", median),
    }


def _points(validation: pd.DataFrame, rows: pd.DataFrame, fold: int, earlier: bool) -> pd.DataFrame:
    requested = rows[["unit_id", "decision_cycle"]].rename(columns={"decision_cycle": "cycle"})
    if earlier:
        offset = requested.assign(cycle=requested["cycle"] - STABILITY_LAG)
        requested = pd.concat([requested, offset.loc[offset["cycle"].gt(0)]])
    keys = pd.MultiIndex.from_frame(validation[POINT_KEY])
    positions = keys.get_indexer(pd.MultiIndex.from_frame(requested[POINT_KEY]))
    if (positions < 0).any():
        raise ValueError("An ADR 020 decision cycle is missing from the training history")
    return (
        validation.iloc[positions][[*POINT_KEY, "rul_linear"]]
        .rename(columns={"rul_linear": "true_rul"})
        .assign(fold=fold)
        .sort_values(POINT_KEY)
    )


def _relative(path: Path) -> str:
    return path.relative_to(project_root()).as_posix()


@dataclass(frozen=True)
class StudyInput:
    """The saved ADR 020 outputs and training frames used by this run."""

    config: TrainingConfig
    source: DataConfig
    data: DataConfig
    source_cycles: pd.DataFrame
    cycles: pd.DataFrame
    outcomes: pd.DataFrame
    deadline: float

    @property
    def is_transfer(self) -> bool:
        return self.data.subset == "FD003"

    def reference(self, family: str, fold: int) -> Calibration:
        return calibration_from(self.source_cycles, family, set() if fold == -1 else {fold})

    def provenance(self, shap_path: Path, fault_model: Path | None = None) -> dict[str, str]:
        history = _relative(raw_paths(self.data.raw_dir, self.data.subset)[0])
        fitting = _relative(raw_paths(self.source.raw_dir, self.source.subset)[0])
        cycle_path = _relative(self.data.metrics_dir() / CACHE_NAME)
        outcome_path = _relative(self.source.metrics_dir() / OUTCOMES)
        return {
            "identity": f"{history}; ADR 020 {outcome_path}",
            "decision": f"{outcome_path}; ADR 020, ratio {MAIN_RATIO}, L={LEAD}",
            "predicted_rul": (
                f"{_relative(fault_model)}; frozen GRU at the injected input"
                if fault_model is not None
                else f"{cycle_path}, pred_<model>"
            ),
            "threshold": f"{outcome_path}, tau",
            "m4_interval": (
                f"maintenance.simulator.calibration_from on "
                f"{_relative(self.source.metrics_dir() / CACHE_NAME)}; "
                "evaluation.conformal.predict_bounds (ADR 016/020)"
            ),
            "maintenance_cycle": f"{outcome_path}, maintenance_cycle; null for a diagnostic",
            "shap": f"{_relative(shap_path)}; explain.shap_values signed sensor sums",
            "trend": (
                f"{history}; explain.decisions._sensor_evidence; "
                f"population standard deviation over cycles 1–{WINDOW} in {fitting}"
            ),
            "autoencoder": (
                "Unavailable for the injected input; no saved replay score"
                if fault_model is not None
                else f"{cycle_path}, ae_warning, ae_score, ae_threshold"
            ),
            "sensor_checks": f"robustness.checks.SensorRules; {history}, fitting limits from {fitting}",
            "confidence": "explain.decisions.build_explanation, ADR 023 confidence rule",
        }


def _flags(rules: SensorRules, history: pd.DataFrame) -> dict[str, list[int]]:
    values, cycles = raw_windows(history, list(rules.sensors), WINDOW, history.index[-1:])
    flags = rules.sensor_flags(values, np.minimum(cycles, WINDOW))
    return {
        name: [sensor_number(rules.sensors[i]) for i in np.flatnonzero(mask[0])]
        for name, mask in flags.items()
    }


def _interval(calibration: Calibration, prediction: float) -> tuple[float, float]:
    lower, upper = predict_bounds(
        calibration, INTERVAL_METHOD, INTERVAL_LEVEL, np.array([prediction])
    )
    return float(lower[0]), float(upper[0])


def _record(
    study: StudyInput,
    row,
    prior: pd.DataFrame,
    family: str,
    attribution: Attribution,
    history: pd.DataFrame,
    rules: SensorRules,
    sigma: pd.Series,
    calibration: Calibration,
) -> dict:
    prediction = float(prior[f"pred_{family}"].iloc[-1])
    maintenance, cycle = int(row.maintenance_cycle), int(row.decision_cycle)
    sources = study.provenance(attribution.source)
    warning = prior["ae_warning"].to_numpy(dtype=bool)
    if study.is_transfer:
        interval = int(row.interval)
        if warning_run_end(warning) != cycle or max(interval, cycle + LEAD) != maintenance:
            raise ValueError("Saved P4 fallback does not match its warning stream")
        sources["fallback"] = f"{sources['threshold']}; interval column; policies.warning_run_end"
        options = {"warning_streak": WARNING_RUN, "fixed_interval": interval}
    else:
        estimates = prior[f"pred_{family}"]
        if (
            prediction > row.tau
            or estimates.iloc[:-1].le(row.tau).any()
            or maintenance != cycle + LEAD
        ):
            raise ValueError("Saved P2 decision does not match its first threshold crossing")
        options = {}
    context = DecisionContext(
        study.data.subset,
        int(row.unit_id),
        cycle,
        family,
        None if study.is_transfer else int(row.fold),
        "warning_fallback" if study.is_transfer else "point_estimate",
        prediction,
        float(row.tau),
        _interval(calibration, prediction),
        maintenance,
        bool(warning[-1]),
        float(prior["ae_score"].iloc[-1]),
        float(prior["ae_threshold"].iloc[-1]),
        **options,
    )
    return build_explanation(
        context, history, attribution.values, sigma, _flags(rules, history), sources
    )


def _zero_fault(
    study: StudyInput,
    model: FrozenModel,
    fold: Fold,
    row,
    points: pd.DataFrame,
    rules: SensorRules,
    sigma: pd.Series,
    calibration: Calibration,
    stats: CacheStats,
) -> dict | None:
    cycle = int(row.decision_cycle)
    if cycle < FAULT_STEPS:
        return None
    ranking_path = study.source.metrics_dir() / IMPORTANCE
    importance = json.loads(ranking_path.read_text(encoding="utf-8"))["importance"]
    sensor = importance[0]["sensor"]
    unit = int(row.unit_id)
    selected = points.loc[points["unit_id"].eq(unit) & points["cycle"].eq(cycle)]
    prefix = causal_history(fold.validation, unit, cycle)
    injected = inject_engine(prefix, unit, cycle - FAULT_STEPS + 1, [sensor], "zero", {sensor: 0.0})
    legacy = points_for(fold)
    legacy = legacy.loc[legacy["cycle"].ge(FAULT_STEPS)]
    suffix = f"gru_fold{fold.fold}_zero_{sensor}.npz"
    attr = explain_points(
        model,
        injected,
        selected,
        study.data.metrics_dir() / "decision_shap_cache" / suffix,
        legacy,
        study.data.metrics_dir() / "shap_cache" / suffix,
        stats,
        study.deadline,
        fault_sensor=sensor,
        clean_validation=fold.validation,
    )[(unit, cycle)]
    sources = study.provenance(attr.source, model.path)
    sources["fault"] = f"{_relative(ranking_path)}, GRU importance; robustness.faults.inject_engine"
    context = DecisionContext(
        "FD001",
        unit,
        cycle,
        "gru",
        fold.fold,
        "sensor_fault",
        attr.prediction,
        float(row.tau),
        _interval(calibration, attr.prediction),
        None,
        None,
        fault_sensor=sensor_number(sensor),
        fault_steps=FAULT_STEPS,
    )
    return build_explanation(
        context, injected, attr.values, sigma, _flags(rules, injected), sources
    )


@dataclass
class FamilyResult:
    """Outputs for a complete study family."""

    records: list[dict]
    evaluations: list[dict]
    cache: CacheStats
    max_prediction_gap: float
    fault_card: dict | None
    fault_skipped: str | None = None


def explain_family(
    study: StudyInput,
    family: str,
    folds: list[Fold],
    fault_unit: int | None = None,
) -> FamilyResult:
    """Evaluate a family using saved decisions and simulator-aligned SHAP inputs."""
    result = FamilyResult([], [], CacheStats(), 0.0, None)
    rng = np.random.default_rng(SEED)
    for fold in folds:
        if perf_counter() >= study.deadline:
            raise TimeoutError("ADR 023 time budget reached")
        print(f"{study.data.subset} {family} fold {fold.fold}: explaining decisions", flush=True)
        rows = study.outcomes.loc[
            study.outcomes["model"].eq(family)
            & study.outcomes["fold"].eq(fold.fold)
            & study.outcomes["decision_cycle"].gt(0)
        ].sort_values("unit_id")
        if study.is_transfer:
            rows = rows.loc[rows["fallback"]]
        if rows.empty:
            continue
        calibration = study.reference(family, fold.fold)
        model = load_frozen_model(
            study.source.models_dir(), family, fold.fold, fold.fitting, study.config
        )
        points = _points(fold.validation, rows, fold.fold, earlier=not study.is_transfer)
        if study.is_transfer:
            legacy = fold.endpoints
            prefix = f"{family}_transfer"
        else:
            legacy = points_for(fold)
            prefix = f"{family}_fold{fold.fold}"
        name = prefix + ("_clean.npz" if family == "gru" else ".npz")
        attrs = explain_points(
            model,
            fold.validation,
            points,
            study.data.metrics_dir() / "decision_shap_cache" / name,
            legacy,
            study.data.metrics_dir() / "shap_cache" / name,
            result.cache,
            study.deadline,
        )
        ref = study.cycles.loc[study.cycles["fold"].eq(fold.fold)].set_index(POINT_KEY)
        gaps = [abs(attr.prediction - ref.at[key, f"pred_{family}"]) for key, attr in attrs.items()]
        maximum = float(max(gaps))
        if not np.isfinite(gaps).all() or maximum > CHECK_TOLERANCE:
            raise ValueError(
                f"{family} fold {fold.fold} differs from ADR 020 by {maximum:.6g} cycles"
            )
        result.max_prediction_gap = max(maximum, result.max_prediction_gap)
        fit_raw, fit_cycles = raw_windows(fold.fitting, model.sensors, WINDOW)
        rules = SensorRules.fit(
            model.sensors,
            fold.fitting[model.sensors],
            fit_raw,
            np.minimum(fit_cycles, WINDOW),
        )
        first = fold.fitting.loc[fold.fitting["cycle"].le(WINDOW), model.sensors]
        means, sigma = first.mean(), first.std(ddof=0)

        def predict(frame, endpoints, model=model):
            inputs, lengths = model.transform(frame, endpoints)
            return model.predict(inputs, lengths)

        for row in rows.itertuples(index=False):
            if perf_counter() >= study.deadline:
                raise TimeoutError("ADR 023 time budget reached")
            unit, cycle = int(row.unit_id), int(row.decision_cycle)
            attr = attrs[unit, cycle]
            history = causal_history(fold.validation, unit, cycle)
            prior = ref.loc[(unit, slice(1, cycle)), :].sort_index()
            record = _record(study, row, prior, family, attr, history, rules, sigma, calibration)
            result.records.append(record)
            if study.is_transfer:
                continue
            drivers, _ = ranked_sensors(attr.values)
            previous = attrs.get((unit, cycle - STABILITY_LAG))
            earlier_drivers = None if previous is None else ranked_sensors(previous.values)[0]
            evaluation = {
                "unit_id": unit,
                "cycle": cycle,
                "stability": None if earlier_drivers is None else jaccard(drivers, earlier_drivers),
                "counterfactual": counterfactual(
                    history.tail(WINDOW) if family == "gru" else history,
                    model.sensors,
                    drivers,
                    means,
                    float(row.tau),
                    predict,
                    rng,
                ),
            }
            result.evaluations.append(evaluation)
            if fault_unit == unit:
                if not (study.source.metrics_dir() / IMPORTANCE).is_file():
                    result.fault_skipped = "saved ADR 018 GRU importance ranking unavailable"
                    continue
                try:
                    result.fault_card = _zero_fault(
                        study,
                        model,
                        fold,
                        row,
                        points,
                        rules,
                        sigma,
                        calibration,
                        result.cache,
                    )
                except TimeoutError as error:
                    result.fault_skipped = str(error)
                else:
                    if result.fault_card is None:
                        result.fault_skipped = "decision history is shorter than the fault window"
    return result


def _overlap(values: list[float | None]) -> dict:
    completed = [value for value in values if value is not None]
    return {
        "evaluated": len(completed),
        "excluded": len(values) - len(completed),
        "mean": float(np.mean(completed)) if completed else None,
        "values": completed,
    }


def _family_summary(result: FamilyResult, rows: pd.DataFrame) -> dict:
    result_row = {
        "decisions_explained": len(result.records),
        "no_decision": sorted(int(x) for x in rows.loc[rows["decision_cycle"].eq(0), "unit_id"]),
        "failures": sorted(int(x) for x in rows.loc[~rows["planned"], "unit_id"]),
        "low_confidence": sum(record["confidence"]["level"] == "low" for record in result.records),
        "max_prediction_gap": result.max_prediction_gap,
        "cache": asdict(result.cache),
    }
    if result.evaluations:
        trials = [
            row["counterfactual"] for row in result.evaluations if row["counterfactual"] is not None
        ]
        result_row["stability"] = _overlap([row["stability"] for row in result.evaluations])
        targeted = sum(row["targeted_delayed"] for row in trials)
        random_delayed = sum(row["random_delayed"] for row in trials)
        count = len(trials)
        result_row["counterfactual"] = {
            "evaluated": count,
            "excluded": len(result.evaluations) - count,
            "targeted_delayed": targeted,
            "random_delayed": random_delayed,
            "random_trials": count * RANDOM_REPEATS,
            "targeted_rate": targeted / count if count else None,
            "random_rate": random_delayed / (count * RANDOM_REPEATS) if count else None,
            "points": result.evaluations,
        }
    elif result.records and result.records[0]["type"] == "warning_fallback":
        matches = []
        for row in result.records:
            evidence = [*row["drivers"]]
            if row["counter_evidence"] is not None:
                evidence.append(row["counter_evidence"])
            matches.append(set(SHIFT_SENSORS) & {sensor["sensor"] for sensor in evidence})
        counts = Counter(sensor for match in matches for sensor in match)
        result_row["shift_sensors"] = {
            "evaluated": len(matches),
            "detected": sum(bool(match) for match in matches),
            "rate": sum(bool(match) for match in matches) / len(matches),
            "sensor_counts": {sensor: counts[sensor] for sensor in SHIFT_SENSORS},
        }
    return result_row


def _paired(results: dict[str, FamilyResult]) -> dict | None:
    if not {"gru", "xgboost"} <= results.keys():
        return None
    left, right = (
        {
            row["unit_id"]: [driver["sensor"] for driver in row["drivers"]]
            for row in results[family].records
        }
        for family in ("gru", "xgboost")
    )
    paired = sorted(left.keys() & right.keys())
    stats = _overlap([jaccard(left[unit], right[unit]) for unit in paired])
    stats["engines_with_both_decisions"] = len(paired)
    return stats


def _outcomes(saved: pd.DataFrame, scenario: str, policy: str) -> pd.DataFrame:
    rows = saved.loc[
        saved["scenario"].eq(scenario) & saved["policy"].eq(policy) & saved["ratio"].eq(MAIN_RATIO)
    ]
    if any(len(rows.loc[rows["model"].eq(model)]) != 100 for model in ("gru", "xgboost")):
        raise ValueError(f"Expected 100 ADR 020 outcomes per model for {scenario} {policy}")
    if rows.duplicated(["model", "unit_id"]).any():
        raise ValueError("Duplicate engine outcomes in the saved ADR 020 results")
    return rows


def _write_jsonl(path, results):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for family in results:
            for row in sorted(family.records, key=lambda row: row["unit_id"]):
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def run_study(config: TrainingConfig, budget_minutes: float) -> tuple[dict, dict]:
    """Run the registered stages in budget order and write both JSONL datasets."""
    start = perf_counter()
    deadline = start + budget_minutes * 60
    source, target = load_data_config("FD001"), load_data_config("FD003")
    source_frame = load_training_frame(source, config)
    saved = pd.read_csv(source.metrics_dir() / OUTCOMES)
    source_cycles = prepare_cycle_table(pd.read_csv(source.metrics_dir() / CACHE_NAME))
    s1, s2 = _outcomes(saved, "S1", "P2"), _outcomes(saved, "S2", "P4")
    cases = select_cases(s1.loc[s1["model"].eq("gru")], s2.loc[s2["model"].eq("gru")])
    summary = {
        "settings": {
            "cost_ratio": MAIN_RATIO,
            "planning_cycles": LEAD,
            "stability_lag": STABILITY_LAG,
            "window": WINDOW,
            "seed": SEED,
            "background_windows": BACKGROUND_SIZE,
            "gradient_draws": GRADIENT_DRAWS,
            "random_repeats": RANDOM_REPEATS,
            "budget_minutes": budget_minutes,
        },
        "families": {},
        "skipped": {},
        "seconds": {},
        "case_engines": cases,
    }
    source_folds = evaluation_folds(source_frame, config)
    inputs = StudyInput(config, source, source, source_cycles, source_cycles, s1, deadline)
    fd001: dict[str, FamilyResult] = {}
    fd003: dict[str, FamilyResult] = {}

    def evaluate(study, folds, family, results, projected=0.0):
        label = f"{study.data.subset} {family}"
        paths = [checkpoint(source.models_dir(), family, fold.fold) for fold in folds]
        if any(not path.is_file() for path in paths):
            missing = ", ".join(path.name for path in paths if not path.is_file())
            summary["skipped"][label] = f"saved checkpoint unavailable ({missing})"
            return
        if perf_counter() + projected >= deadline:
            summary["skipped"][label] = "projected work exceeds the remaining budget"
            return
        subset_cases = cases["zero_fault"] if label == "FD001 gru" else None
        family_start = perf_counter()
        try:
            result = explain_family(study, family, folds, subset_cases)
        except TimeoutError as error:
            summary["skipped"][label] = str(error)
            return
        results[family] = result
        summary["seconds"][label] = perf_counter() - family_start
        summary["families"][label] = _family_summary(
            result, study.outcomes.loc[study.outcomes["model"].eq(family)]
        )

    evaluate(inputs, source_folds, "gru", fd001)
    if "gru" in fd001:
        if fd001["gru"].fault_skipped:
            summary["skipped"]["FD001 zero-fault card"] = fd001["gru"].fault_skipped
        estimate = summary["seconds"]["FD001 gru"]
        evaluate(inputs, source_folds, "xgboost", fd001, projected=estimate)
        try:
            target_frame = load_training_frame(target, config)
            target_cycles = prepare_cycle_table(pd.read_csv(target.metrics_dir() / CACHE_NAME))
        except FileNotFoundError as error:
            summary["skipped"]["FD003"] = (
                f"missing ADR 020 training-study input ({Path(error.filename).name})"
            )
        else:
            legacy_points = pd.concat(
                [points_for(fold) for fold in evaluation_folds(target_frame, config)]
            )
            transfer = StudyInput(
                config, source, target, source_cycles, target_cycles, s2, deadline
            )
            transfer_folds = [Fold(0, -1, source_frame, target_frame, legacy_points)]
            cache = fd001["gru"].cache
            per_query = cache.fresh_seconds / max(cache.fresh, 1)
            fallback_count = int(s2.loc[s2["model"].eq("gru"), "fallback"].sum())
            evaluate(
                transfer,
                transfer_folds,
                "gru",
                fd003,
                projected=estimate + 3 * per_query * fallback_count,
            )
            evaluate(transfer, transfer_folds, "xgboost", fd003, projected=estimate)
    else:
        summary["skipped"]["FD001 xgboost"] = "FD001 GRU has priority and did not complete"
        summary["skipped"]["FD003"] = "FD001 GRU has priority and did not complete"

    for data, results in ((source, fd001), (target, fd003)):
        data.metrics_dir().mkdir(parents=True, exist_ok=True)
        _write_jsonl(data.metrics_dir() / EXPLANATIONS, results.values())
    summary["gru_xgboost_overlap"] = _paired(fd001)
    first_records = {row["unit_id"]: row for row in fd001["gru"].records} if "gru" in fd001 else {}
    transfer_records = (
        {row["unit_id"]: row for row in fd003["gru"].records} if "gru" in fd003 else {}
    )
    cards = {
        "near_median_decision": first_records.get(cases["near_median_decision"]),
        "shortest_life": first_records.get(cases["shortest_life"]),
        "warning_fallback": transfer_records.get(cases["warning_fallback"]),
        "zero_fault": fd001["gru"].fault_card if "gru" in fd001 else None,
    }
    summary["seconds"]["total"] = perf_counter() - start
    return summary, cards
