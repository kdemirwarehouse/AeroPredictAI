"""Historical ADR 006-023 backfill into local MLflow (ADR 024).

Reads saved JSON/CSV experiment summaries under ``artifacts/metrics/`` without
rerunning any experiment, training any model, or opening any NASA test file.
Every metric is copied verbatim from its source file and verified to have zero
difference after logging.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from aeropredict.config import project_root
from aeropredict.tracking.mlflow_utils import (
    create_logged_run,
    ensure_experiment,
    find_run_by_tag,
    git_metadata,
    is_finite_number,
    read_run_metrics,
    sanitize_metric_name,
    source_file_tags,
)

BACKFILL_SCHEMA_VERSION = "1"


@dataclasses.dataclass(frozen=True)
class RunSpec:
    """Normalized specification for one parent or child backfilled MLflow run."""

    key: str
    run_name: str
    adr: str
    subset: str
    family: str
    variant: str
    protocol: str
    official_test_opened: bool
    metrics: dict[str, float]
    params: dict[str, Any] = dataclasses.field(default_factory=dict)
    extra_tags: dict[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ExperimentSpec:
    """One backfilled MLflow experiment consisting of a parent run and child runs."""

    experiment_name: str
    adr: str
    subset: str
    source_files: tuple[Path, ...]
    parent: RunSpec
    children: tuple[RunSpec, ...]


@dataclasses.dataclass(frozen=True)
class SkippedExperiment:
    """Record of an ADR experiment skipped because its local summary files are absent."""

    experiment_name: str
    adr: str
    subset: str
    missing_files: tuple[str, ...]
    reason: str


@dataclasses.dataclass(frozen=True)
class BackfillReport:
    """Summary of one backfill execution and its zero-difference metric verification."""

    experiments_processed: int
    runs_created: int
    runs_reused: int
    metrics_verified: int
    mismatches: tuple[str, ...]
    skipped: tuple[SkippedExperiment, ...]
    experiment_counts: dict[str, dict[str, int]]


def _load_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _add_metric(target: dict[str, float], name: str, value: Any) -> None:
    """Insert a verbatim finite numeric metric under its sanitized MLflow key."""
    if is_finite_number(value):
        target[sanitize_metric_name(name)] = float(value)


def _flatten_numeric(
    obj: Mapping[str, Any],
    prefix: str,
    target: dict[str, float],
    *,
    skip_keys: frozenset[str] = frozenset(),
) -> None:
    """Copy verbatim finite numbers from a nested mapping (including 2-element CI lists)."""
    for key, value in obj.items():
        if key in skip_keys:
            continue
        full = f"{prefix}_{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            _flatten_numeric(value, full, target, skip_keys=skip_keys)
        elif (
            isinstance(value, list)
            and len(value) == 2
            and all(is_finite_number(item) for item in value)
        ):
            _add_metric(target, f"{full}_low", value[0])
            _add_metric(target, f"{full}_high", value[1])
        else:
            _add_metric(target, full, value)


def _candidate_adr(model: str, target: str) -> str:
    """Return the originating ADR for a benchmark-card candidate."""
    if target == "onset" or model.endswith("_onset"):
        return "ADR 019"
    if model.startswith("zs2_"):
        return "ADR 014"
    if model.startswith("zs_"):
        return "ADR 013"
    if model in {"transformer", "patchtst"}:
        return "ADR 010"
    if model == "cnn_v2":
        return "ADR 009"
    if model in {"mlp", "lstm", "gru", "cnn"}:
        return "ADR 007"
    return "ADR 006"


def _candidate_family(model: str) -> str:
    """Return the canonical family tag for a model identifier."""
    if model.endswith("_temporal_onset"):
        return model.removesuffix("_temporal_onset")
    if model.endswith("_onset"):
        return model.removesuffix("_onset")
    return model


def _build_benchmark_card(
    metrics_root: Path,
    subset: str,
    experiment_name: str,
    adr_label: str,
) -> ExperimentSpec | SkippedExperiment:
    card_path = metrics_root / subset / "benchmark_card.json"
    if not card_path.exists():
        return SkippedExperiment(
            experiment_name=experiment_name,
            adr=adr_label,
            subset=subset,
            missing_files=(str(card_path),),
            reason="benchmark_card.json not present in local checkout",
        )
    card = _load_json(card_path)
    protocol_info = card.get("protocol", {})
    protocol_name = str(protocol_info.get("name", "repeated_group_cv"))
    parent_metrics: dict[str, float] = {}
    _flatten_numeric(card.get("stability", {}), "stability", parent_metrics)
    _add_metric(parent_metrics, "candidates_count", len(card.get("ranking", [])))
    parent = RunSpec(
        key=f"{experiment_name}:parent",
        run_name=f"{subset} benchmark card",
        adr=adr_label,
        subset=subset,
        family="all",
        variant="benchmark_card",
        protocol=protocol_name,
        official_test_opened=False,
        metrics=parent_metrics,
        params=dict(protocol_info),
        extra_tags={"best_candidate": json.dumps(card.get("best", {}), sort_keys=True)},
    )

    bands_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in card.get("bands", []):
        bkey = (str(row["model"]), str(row["feature_mode"]), str(row["target"]))
        bands_by_key.setdefault(bkey, []).append(row)

    children: list[RunSpec] = []
    for row in card.get("ranking", []):
        model = str(row["model"])
        feature_mode = str(row["feature_mode"])
        target = str(row["target"])
        variant = f"{model} · {feature_mode} · {target}"
        c_metrics: dict[str, float] = {}
        _flatten_numeric(row, "", c_metrics)
        for band_row in bands_by_key.get((model, feature_mode, target), ()):
            band = str(band_row["rul_band"])
            _add_metric(c_metrics, f"band_{band}_rmse", band_row.get("rmse"))
            _add_metric(c_metrics, f"band_{band}_bias", band_row.get("bias"))
            _add_metric(c_metrics, f"band_{band}_n", band_row.get("n"))
        adr = _candidate_adr(model, target) if subset == "FD001" else adr_label
        children.append(
            RunSpec(
                key=f"{experiment_name}:{model}:{feature_mode}:{target}",
                run_name=variant,
                adr=adr,
                subset=subset,
                family=_candidate_family(model),
                variant=variant,
                protocol=protocol_name,
                official_test_opened=False,
                metrics=c_metrics,
                params={
                    "model": model,
                    "feature_mode": feature_mode,
                    "target": target,
                    "n_folds": protocol_info.get("n_folds"),
                    "n_repeats": protocol_info.get("n_repeats"),
                    "selection_max_rul": protocol_info.get("selection_max_rul"),
                },
                extra_tags={
                    "indistinguishable_from_best": str(
                        bool(row.get("indistinguishable_from_best", False))
                    ).lower()
                },
            )
        )
    return ExperimentSpec(
        experiment_name=experiment_name,
        adr=adr_label,
        subset=subset,
        source_files=(card_path,),
        parent=parent,
        children=tuple(children),
    )


def _build_day2_official_test(metrics_root: Path) -> ExperimentSpec | SkippedExperiment:
    base = metrics_root / "FD001"
    final_path = base / "day2_final.json"
    metrics_csv = base / "day2_official_test_metrics.csv"
    selection_path = base / "selection.json"
    missing = [str(p) for p in (final_path, metrics_csv) if not p.exists()]
    if missing:
        return SkippedExperiment(
            experiment_name="day2-official-test-fd001",
            adr="ADR 008",
            subset="FD001",
            missing_files=tuple(missing),
            reason="Day 2 official test summary files missing",
        )
    final_data = _load_json(final_path)
    source_paths = [final_path, metrics_csv]
    parent_metrics: dict[str, float] = {}
    _add_metric(parent_metrics, "official_test_engines", final_data.get("official_test_engines"))
    _add_metric(
        parent_metrics,
        "bundle_reload_max_abs_difference",
        final_data.get("bundle_reload_max_abs_difference"),
    )
    if selection_path.exists():
        source_paths.append(selection_path)
        selection = _load_json(selection_path)
        _add_metric(parent_metrics, "selection_max_rul", selection.get("selection_max_rul"))
        _add_metric(parent_metrics, "folds_used", selection.get("folds_used"))

    parent = RunSpec(
        key="day2-official-test-fd001:parent",
        run_name="ADR 008 Day 2 official test (FD001)",
        adr="ADR 008",
        subset="FD001",
        family="all",
        variant=str(final_data.get("selected", "gru · window · piecewise")),
        protocol="official_test_100",
        official_test_opened=True,
        metrics=parent_metrics,
        params={
            "selected": final_data.get("selected"),
            "selected_family": final_data.get("selected_family"),
            "seeds": final_data.get("seeds"),
            "test_rul_range": final_data.get("test_rul_range"),
        },
        extra_tags={"test_ledger_row": "4"},
    )

    frame = pd.read_csv(metrics_csv)
    children: list[RunSpec] = []
    for record in frame.to_dict(orient="records"):
        model = str(record["model"])
        feature_mode = str(record["feature_mode"])
        target = str(record["target"])
        variant = f"{model} · {feature_mode} · {target}"
        c_metrics: dict[str, float] = {}
        for col, val in record.items():
            if col not in {"family", "model", "feature_mode", "target", "seeds"}:
                _add_metric(c_metrics, str(col), val)
        children.append(
            RunSpec(
                key=f"day2-official-test-fd001:{model}:{feature_mode}:{target}",
                run_name=f"{record['family']} ({variant})",
                adr="ADR 008",
                subset="FD001",
                family=model,
                variant=variant,
                protocol="official_test_100",
                official_test_opened=True,
                metrics=c_metrics,
                params={
                    "family_display": record.get("family"),
                    "feature_mode": feature_mode,
                    "target": target,
                    "seeds": record.get("seeds") if pd.notna(record.get("seeds")) else "none",
                },
                extra_tags={"test_ledger_row": "4"},
            )
        )
    return ExperimentSpec(
        experiment_name="day2-official-test-fd001",
        adr="ADR 008",
        subset="FD001",
        source_files=tuple(source_paths),
        parent=parent,
        children=tuple(children),
    )


def _build_cnn_diagnosis(metrics_root: Path) -> ExperimentSpec | SkippedExperiment:
    path = metrics_root / "FD001" / "cnn_diagnosis.json"
    if not path.exists():
        return SkippedExperiment(
            experiment_name="cnn-diagnosis-fd001",
            adr="ADR 009",
            subset="FD001",
            missing_files=(str(path),),
            reason="cnn_diagnosis.json not present in local checkout",
        )
    data = _load_json(path)
    parent_metrics: dict[str, float] = {}
    if isinstance(data.get("saved_tables"), Mapping):
        _flatten_numeric(data["saved_tables"], "saved_tables", parent_metrics)
    parent = RunSpec(
        key="cnn-diagnosis-fd001:parent",
        run_name="ADR 009/010 single-fold diagnosis (FD001)",
        adr="ADR 009",
        subset="FD001",
        family="all",
        variant="single_fold_diagnosis",
        protocol="repeat0_fold0_diagnosis",
        official_test_opened=False,
        metrics=parent_metrics,
        params={"fold": data.get("fold")},
    )
    children: list[RunSpec] = []
    for key, value in data.items():
        if key in {"fold", "saved_tables"} or not isinstance(value, Mapping):
            continue
        c_metrics: dict[str, float] = {}
        _flatten_numeric(value, "", c_metrics)
        children.append(
            RunSpec(
                key=f"cnn-diagnosis-fd001:{key}",
                run_name=f"diagnosis · {key}",
                adr="ADR 010" if key in {"patchtst", "transformer"} else "ADR 009",
                subset="FD001",
                family=str(key),
                variant=f"{key} · fold0_diagnosis",
                protocol="repeat0_fold0_diagnosis",
                official_test_opened=False,
                metrics=c_metrics,
            )
        )
    return ExperimentSpec(
        experiment_name="cnn-diagnosis-fd001",
        adr="ADR 009",
        subset="FD001",
        source_files=(path,),
        parent=parent,
        children=tuple(children),
    )


def _build_conformal_cv(
    metrics_root: Path,
    *,
    experiment_name: str,
    adr: str,
    cv_filename: str,
    selection_filename: str,
) -> ExperimentSpec | SkippedExperiment:
    base = metrics_root / "FD001"
    cv_path = base / cv_filename
    sel_path = base / selection_filename
    if not cv_path.exists():
        return SkippedExperiment(
            experiment_name=experiment_name,
            adr=adr,
            subset="FD001",
            missing_files=(str(cv_path),),
            reason=f"{cv_filename} not present in local checkout",
        )
    cv_data = _load_json(cv_path)
    source_paths = [cv_path]
    parent_params: dict[str, Any] = {"selection_model": cv_data.get("selection_model")}
    parent_metrics: dict[str, float] = {}
    if sel_path.exists():
        source_paths.append(sel_path)
        sel = _load_json(sel_path)
        parent_params["selected"] = sel.get("selected")
        parent_params["reason"] = sel.get("reason")
        for key in (
            "primary_level",
            "tolerance",
            "coverage_tolerance",
            "danger_margin",
            "min_narrowing",
            "width_tie",
            "normalizer_c",
            "buckets",
        ):
            _add_metric(parent_metrics, key, sel.get(key))

    parent = RunSpec(
        key=f"{experiment_name}:parent",
        run_name=f"{adr} cross-conformal CV (FD001)",
        adr=adr,
        subset="FD001",
        family="all",
        variant=str(parent_params.get("selected", "conformal_cv")),
        protocol="cross_conformal_cv_5x3",
        official_test_opened=False,
        metrics=parent_metrics,
        params=parent_params,
    )

    children: list[RunSpec] = []
    for model, rows in cv_data.get("results", {}).items():
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault(str(row["method"]), []).append(row)
        for method, method_rows in grouped.items():
            c_metrics: dict[str, float] = {}
            for row in method_rows:
                lvl = int(round(float(row["level"]) * 100))
                band = str(row["band"])
                prefix = f"L{lvl}_{band}"
                for field in (
                    "coverage",
                    "coverage_std",
                    "width",
                    "width_std",
                    "danger",
                    "danger_std",
                    "n",
                    "folds",
                ):
                    _add_metric(c_metrics, f"{prefix}_{field}", row.get(field))
            children.append(
                RunSpec(
                    key=f"{experiment_name}:{model}:{method}",
                    run_name=f"{model} · {method}",
                    adr=adr,
                    subset="FD001",
                    family=str(model),
                    variant=f"{model} · {method}",
                    protocol="cross_conformal_cv_5x3",
                    official_test_opened=False,
                    metrics=c_metrics,
                    params={"model": model, "method": method},
                )
            )
    return ExperimentSpec(
        experiment_name=experiment_name,
        adr=adr,
        subset="FD001",
        source_files=tuple(source_paths),
        parent=parent,
        children=tuple(children),
    )


def _build_conformal_test(
    metrics_root: Path,
    *,
    experiment_name: str,
    adr: str,
    filename: str,
    ledger_row: str,
) -> ExperimentSpec | SkippedExperiment:
    path = metrics_root / "FD001" / filename
    if not path.exists():
        return SkippedExperiment(
            experiment_name=experiment_name,
            adr=adr,
            subset="FD001",
            missing_files=(str(path),),
            reason=f"{filename} not present in local checkout",
        )
    data = _load_json(path)
    model = str(data.get("model", "gru"))
    method = str(data.get("method", "unknown"))
    parent_metrics: dict[str, float] = {}
    for field in ("endpoints", "calibration_cutoffs", "calibration_engine_weight"):
        _add_metric(parent_metrics, field, data.get(field))
    parent = RunSpec(
        key=f"{experiment_name}:parent",
        run_name=f"{adr} conformal official test (FD001)",
        adr=adr,
        subset="FD001",
        family=model,
        variant=f"{model} · {method}",
        protocol="official_test_100",
        official_test_opened=True,
        metrics=parent_metrics,
        params={"model": model, "method": method, "levels": data.get("levels")},
        extra_tags={"test_ledger_row": ledger_row},
    )
    c_metrics: dict[str, float] = {}
    for lvl_key, band_map in data.get("metrics", {}).items():
        if isinstance(band_map, Mapping):
            for band, stats in band_map.items():
                if isinstance(stats, Mapping):
                    _flatten_numeric(stats, f"L{lvl_key}_{band}", c_metrics)
    child = RunSpec(
        key=f"{experiment_name}:{model}:{method}",
        run_name=f"{model} · {method} · official_test",
        adr=adr,
        subset="FD001",
        family=model,
        variant=f"{model} · {method}",
        protocol="official_test_100",
        official_test_opened=True,
        metrics=c_metrics,
        params={"model": model, "method": method},
        extra_tags={"test_ledger_row": ledger_row},
    )
    return ExperimentSpec(
        experiment_name=experiment_name,
        adr=adr,
        subset="FD001",
        source_files=(path,),
        parent=parent,
        children=(child,),
    )


def _build_transfer(metrics_root: Path) -> ExperimentSpec | SkippedExperiment:
    card_path = metrics_root / "FD003" / "transfer_card.json"
    if not card_path.exists():
        return SkippedExperiment(
            experiment_name="transfer-fd001-to-fd003",
            adr="ADR 012",
            subset="FD001->FD003",
            missing_files=(str(card_path),),
            reason="FD003/transfer_card.json not present in local checkout",
        )
    data = _load_json(card_path)
    parent_metrics: dict[str, float] = {}
    _add_metric(parent_metrics, "selection_max_rul", data.get("selection_max_rul"))
    _add_metric(parent_metrics, "bootstrap_resamples", data.get("bootstrap_resamples"))
    _flatten_numeric(data.get("conformal_shift", {}), "conformal_shift", parent_metrics)
    _flatten_numeric(data.get("clusters", {}), "clusters", parent_metrics)
    parent = RunSpec(
        key="transfer-fd001-to-fd003:parent",
        run_name="ADR 012 FD001-to-FD003 transfer",
        adr="ADR 012",
        subset="FD001->FD003",
        family="all",
        variant="transfer_card",
        protocol="fd001_to_fd003_train_transfer",
        official_test_opened=False,
        metrics=parent_metrics,
        params={"source": data.get("source"), "target": data.get("target")},
    )
    children: list[RunSpec] = []
    for family, stats in data.get("families", {}).items():
        c_metrics: dict[str, float] = {}
        _flatten_numeric(stats, "", c_metrics)
        children.append(
            RunSpec(
                key=f"transfer-fd001-to-fd003:{family}",
                run_name=f"{family} · FD001->FD003",
                adr="ADR 012",
                subset="FD001->FD003",
                family=str(family),
                variant=f"{family} · transfer",
                protocol="fd001_to_fd003_train_transfer",
                official_test_opened=False,
                metrics=c_metrics,
                params={"family": family},
            )
        )
    return ExperimentSpec(
        experiment_name="transfer-fd001-to-fd003",
        adr="ADR 012",
        subset="FD001->FD003",
        source_files=(card_path,),
        parent=parent,
        children=tuple(children),
    )


def _build_zeroshot(
    metrics_root: Path,
    *,
    experiment_name: str,
    adr: str,
    filename: str,
    oracle_key: str,
) -> ExperimentSpec | SkippedExperiment:
    path = metrics_root / "FD001" / filename
    if not path.exists():
        return SkippedExperiment(
            experiment_name=experiment_name,
            adr=adr,
            subset="FD001",
            missing_files=(str(path),),
            reason=f"{filename} not present in local checkout",
        )
    data = _load_json(path)
    parent_metrics: dict[str, float] = {}
    _add_metric(parent_metrics, "max_rul", data.get("max_rul"))
    _add_metric(parent_metrics, "threshold_quantile", data.get("threshold_quantile"))
    _flatten_numeric(data.get(oracle_key, {}), "oracle", parent_metrics)
    _flatten_numeric(data.get("hi_quality", {}), "hi_quality", parent_metrics)
    _flatten_numeric(data.get("conformal_reference", {}), "conformal_ref", parent_metrics)
    parent = RunSpec(
        key=f"{experiment_name}:parent",
        run_name=f"{adr} zero-shot report (FD001)",
        adr=adr,
        subset="FD001",
        family="all",
        variant=filename.removesuffix(".json"),
        protocol="repeated_group_cv_5x3_zeroshot",
        official_test_opened=False,
        metrics=parent_metrics,
        params={"threshold_quantile": data.get("threshold_quantile", 0.5)},
    )

    intervals_by_model = {str(row["model"]): row for row in data.get("intervals", [])}
    children: list[RunSpec] = []
    for row in data.get("errors", []):
        model = str(row["model"])
        c_metrics: dict[str, float] = {}
        _flatten_numeric(row, "", c_metrics)
        if model in intervals_by_model:
            _flatten_numeric(intervals_by_model[model], "interval", c_metrics)
        children.append(
            RunSpec(
                key=f"{experiment_name}:{model}",
                run_name=model,
                adr=adr,
                subset="FD001",
                family=model,
                variant=model,
                protocol="repeated_group_cv_5x3_zeroshot",
                official_test_opened=False,
                metrics=c_metrics,
                params={"model": model},
            )
        )
    return ExperimentSpec(
        experiment_name=experiment_name,
        adr=adr,
        subset="FD001",
        source_files=(path,),
        parent=parent,
        children=tuple(children),
    )


def _build_opnorm(metrics_root: Path, subset: str) -> ExperimentSpec | SkippedExperiment:
    experiment_name = f"operating-conditions-{subset.lower()}"
    base = metrics_root / subset
    report_path = base / "opnorm_report.json"
    card_path = base / "benchmark_card.json"
    if not report_path.exists() and not card_path.exists():
        return SkippedExperiment(
            experiment_name=experiment_name,
            adr="ADR 015",
            subset=subset,
            missing_files=(str(report_path), str(card_path)),
            reason=f"{subset} opnorm_report.json and benchmark_card.json absent locally",
        )
    if card_path.exists() and not report_path.exists():
        return _build_benchmark_card(metrics_root, subset, experiment_name, "ADR 015")
    report = _load_json(report_path)
    parent_metrics: dict[str, float] = {}
    _flatten_numeric(report, "", parent_metrics)
    parent = RunSpec(
        key=f"{experiment_name}:parent",
        run_name=f"ADR 015 operating-condition normalization ({subset})",
        adr="ADR 015",
        subset=subset,
        family="all",
        variant="opnorm_report",
        protocol="repeated_group_cv_5x3_opnorm",
        official_test_opened=False,
        metrics=parent_metrics,
    )
    return ExperimentSpec(
        experiment_name=experiment_name,
        adr="ADR 015",
        subset=subset,
        source_files=(report_path,),
        parent=parent,
        children=(),
    )


def _build_anomaly(metrics_root: Path) -> ExperimentSpec | SkippedExperiment:
    base = metrics_root / "FD001"
    health_path = base / "anomaly_health.json"
    ood_path = base / "anomaly_ood.json"
    missing = [str(p) for p in (health_path, ood_path) if not p.exists()]
    if missing:
        return SkippedExperiment(
            experiment_name="anomaly-detection-fd001",
            adr="ADR 017",
            subset="FD001",
            missing_files=tuple(missing),
            reason="anomaly_health.json or anomaly_ood.json missing locally",
        )
    health = _load_json(health_path)
    ood = _load_json(ood_path)
    parent_metrics: dict[str, float] = {}
    _flatten_numeric(ood.get("full_fit_seconds", {}), "full_fit_seconds", parent_metrics)
    _add_metric(parent_metrics, "main_question_points", ood.get("main_question", {}).get("points"))
    parent = RunSpec(
        key="anomaly-detection-fd001:parent",
        run_name="ADR 017 anomaly detection (health + OOD)",
        adr="ADR 017",
        subset="FD001",
        family="all",
        variant="anomaly_health_and_ood",
        protocol=str(health.get("protocol", "repeat0_5folds")),
        official_test_opened=False,
        metrics=parent_metrics,
        params={"detectors": health.get("detector_names")},
    )

    detectors = list(health.get("detector_names", health.get("detectors", {}).keys()))
    children: list[RunSpec] = []
    for detector in detectors:
        c_metrics: dict[str, float] = {}
        det_health = health.get("detectors", {}).get(detector, {})
        if isinstance(det_health, Mapping):
            _flatten_numeric(det_health, "health", c_metrics)
        for scenario_name, scenario_val in ood.get("scenarios", {}).items():
            if isinstance(scenario_val, Mapping) and detector in scenario_val:
                slug = scenario_name.split()[0].lower()
                _flatten_numeric(scenario_val[detector], f"ood_{slug}", c_metrics)
        mq_det = ood.get("main_question", {}).get(detector)
        if isinstance(mq_det, Mapping):
            _flatten_numeric(mq_det, "selective_fd003", c_metrics)
        children.append(
            RunSpec(
                key=f"anomaly-detection-fd001:{detector}",
                run_name=f"detector · {detector}",
                adr="ADR 017",
                subset="FD001",
                family=str(detector),
                variant=str(detector),
                protocol=str(health.get("protocol", "repeat0_5folds")),
                official_test_opened=False,
                metrics=c_metrics,
                params={"detector": detector},
            )
        )
    return ExperimentSpec(
        experiment_name="anomaly-detection-fd001",
        adr="ADR 017",
        subset="FD001",
        source_files=(health_path, ood_path),
        parent=parent,
        children=tuple(children),
    )


def _build_sensor_faults(metrics_root: Path) -> ExperimentSpec | SkippedExperiment:
    path = metrics_root / "FD001" / "sensor_faults_summary.json"
    if not path.exists():
        return SkippedExperiment(
            experiment_name="sensor-faults-fd001",
            adr="ADR 018",
            subset="FD001",
            missing_files=(str(path),),
            reason="sensor_faults_summary.json not present in local checkout",
        )
    data = _load_json(path)
    parent_metrics: dict[str, float] = {}
    _flatten_numeric(data.get("timings", {}), "timings", parent_metrics)
    _flatten_numeric(data.get("points", {}), "points", parent_metrics)
    _flatten_numeric(data.get("detection", {}), "detection", parent_metrics)
    _flatten_numeric(data.get("silent", {}), "silent", parent_metrics)
    parent = RunSpec(
        key="sensor-faults-fd001:parent",
        run_name="ADR 018 sensor fault robustness (FD001)",
        adr="ADR 018",
        subset="FD001",
        family="all",
        variant="sensor_faults_summary",
        protocol="repeat0_5folds_fault_injection",
        official_test_opened=False,
        metrics=parent_metrics,
        params={
            "models": data.get("models"),
            "fault_steps": data.get("fault_steps"),
            "seed": data.get("seed"),
            "skipped_models": list(data.get("skipped_models", {}).keys()),
        },
    )
    children: list[RunSpec] = []
    for model, fault_map in data.get("sensitivity", {}).items():
        c_metrics: dict[str, float] = {}
        if isinstance(fault_map, Mapping):
            _flatten_numeric(fault_map, "fault", c_metrics)
        repro = data.get("reproduction_max_abs_diff", {}).get(model)
        _add_metric(c_metrics, "reproduction_max_abs_diff", repro)
        clean_model = data.get("clean", {}).get(model)
        if isinstance(clean_model, Mapping):
            _flatten_numeric(clean_model, "clean", c_metrics)
        children.append(
            RunSpec(
                key=f"sensor-faults-fd001:{model}",
                run_name=f"{model} · sensor faults",
                adr="ADR 018",
                subset="FD001",
                family=str(model),
                variant=f"{model} · fault_sensitivity",
                protocol="repeat0_5folds_fault_injection",
                official_test_opened=False,
                metrics=c_metrics,
                params={"model": model},
            )
        )
    return ExperimentSpec(
        experiment_name="sensor-faults-fd001",
        adr="ADR 018",
        subset="FD001",
        source_files=(path,),
        parent=parent,
        children=tuple(children),
    )


def _build_onset(metrics_root: Path) -> ExperimentSpec | SkippedExperiment:
    base = metrics_root / "FD001"
    report_path = base / "onset_report.json"
    pre_path = base / "onset_caps_preanalysis.json"
    if not report_path.exists():
        return SkippedExperiment(
            experiment_name="onset-labels-fd001",
            adr="ADR 019",
            subset="FD001",
            missing_files=(str(report_path),),
            reason="onset_report.json not present in local checkout",
        )
    report = _load_json(report_path)
    source_paths = [report_path]
    parent_metrics: dict[str, float] = {}
    _flatten_numeric(report.get("caps_consistency", {}), "caps_consistency", parent_metrics)
    _flatten_numeric(report.get("gru_conformal_m4", {}), "gru_conformal_m4", parent_metrics)
    if pre_path.exists():
        source_paths.append(pre_path)
        pre = _load_json(pre_path)
        _flatten_numeric(pre.get("summary", {}), "preanalysis", parent_metrics)
        _add_metric(parent_metrics, "preanalysis_seconds", pre.get("seconds"))
    parent = RunSpec(
        key="onset-labels-fd001:parent",
        run_name="ADR 019 engine-specific onset caps (FD001)",
        adr="ADR 019",
        subset="FD001",
        family="all",
        variant="onset_report",
        protocol="repeated_group_cv_5x3_onset",
        official_test_opened=False,
        metrics=parent_metrics,
    )
    children: list[RunSpec] = []
    for fam_name, stats in report.get("families", {}).items():
        c_metrics: dict[str, float] = {}
        _flatten_numeric(stats, "", c_metrics)
        fam_slug = fam_name.lower().split()[0]
        children.append(
            RunSpec(
                key=f"onset-labels-fd001:{fam_slug}",
                run_name=f"{fam_name} · onset vs fixed",
                adr="ADR 019",
                subset="FD001",
                family=fam_slug,
                variant=f"{fam_name} · onset",
                protocol="repeated_group_cv_5x3_onset",
                official_test_opened=False,
                metrics=c_metrics,
                params={"family_label": fam_name},
            )
        )
    return ExperimentSpec(
        experiment_name="onset-labels-fd001",
        adr="ADR 019",
        subset="FD001",
        source_files=tuple(source_paths),
        parent=parent,
        children=tuple(children),
    )


def _build_maintenance(metrics_root: Path) -> ExperimentSpec | SkippedExperiment:
    path = metrics_root / "FD001" / "maintenance_results.json"
    if not path.exists():
        return SkippedExperiment(
            experiment_name="maintenance-simulator",
            adr="ADR 020",
            subset="FD001+FD003",
            missing_files=(str(path),),
            reason="maintenance_results.json not present in local checkout",
        )
    data = _load_json(path)
    parent_metrics: dict[str, float] = {}
    _flatten_numeric(data.get("timings", {}), "timings", parent_metrics)
    _flatten_numeric(data.get("cache", {}), "cache", parent_metrics)
    parent = RunSpec(
        key="maintenance-simulator:parent",
        run_name="ADR 020 maintenance decision simulator",
        adr="ADR 020",
        subset="FD001+FD003",
        family="all",
        variant="maintenance_results",
        protocol="causal_renewal_sim_L10",
        official_test_opened=False,
        metrics=parent_metrics,
        params=dict(data.get("settings", {})),
    )
    children: list[RunSpec] = []
    for scenario_key, scenario_val in data.get("scenarios", {}).items():
        subset = "FD001" if scenario_key == "S1" else "FD003"
        for model, ratio_map in scenario_val.get("models", {}).items():
            c_metrics: dict[str, float] = {}
            for ratio_key, ratio_val in ratio_map.items():
                policies = ratio_val.get("policies", {})
                if isinstance(policies, Mapping):
                    _flatten_numeric(policies, f"r{ratio_key}", c_metrics)
                paired = ratio_val.get("paired", {})
                if isinstance(paired, Mapping):
                    _flatten_numeric(paired, f"r{ratio_key}_paired", c_metrics)
            children.append(
                RunSpec(
                    key=f"maintenance-simulator:{scenario_key}:{model}",
                    run_name=f"{scenario_key} · {model}",
                    adr="ADR 020",
                    subset=subset,
                    family=str(model),
                    variant=f"{scenario_key} · {model}",
                    protocol="causal_renewal_sim_L10",
                    official_test_opened=False,
                    metrics=c_metrics,
                    params={"scenario": scenario_key, "model": model},
                )
            )
    return ExperimentSpec(
        experiment_name="maintenance-simulator",
        adr="ADR 020",
        subset="FD001+FD003",
        source_files=(path,),
        parent=parent,
        children=tuple(children),
    )


def _build_shap(metrics_root: Path) -> ExperimentSpec | SkippedExperiment:
    path = metrics_root / "FD001" / "shap_summary.json"
    if not path.exists():
        return SkippedExperiment(
            experiment_name="shap-faithfulness",
            adr="ADR 021",
            subset="FD001+FD003",
            missing_files=(str(path),),
            reason="shap_summary.json not present in local checkout",
        )
    data = _load_json(path)
    parent_metrics: dict[str, float] = {}
    _flatten_numeric(data.get("timings", {}), "timings", parent_metrics)
    for field in (
        "fd001_cache_hits",
        "xgboost_non_sensor_mean_abs_shap",
        "last_five_share",
        "permutation_spearman",
        "fault_cache_hits",
        "fault_cutoffs_skipped",
    ):
        _add_metric(parent_metrics, field, data.get(field))
    parent = RunSpec(
        key="shap-faithfulness:parent",
        run_name="ADR 021 SHAP explanations and faithfulness",
        adr="ADR 021",
        subset="FD001+FD003",
        family="all",
        variant="shap_summary",
        protocol="repeat0_5folds_shap",
        official_test_opened=False,
        metrics=parent_metrics,
        params=dict(data.get("settings", {})),
    )

    deletion_by_model: dict[str, list[dict[str, Any]]] = {}
    for row in data.get("deletion", []):
        deletion_by_model.setdefault(str(row["model"]), []).append(row)

    children: list[RunSpec] = []
    for model in sorted(data.get("fold_spearman", {}).keys()):
        c_metrics: dict[str, float] = {}
        _add_metric(c_metrics, "fold_spearman", data["fold_spearman"].get(model))
        if model in data.get("points", {}):
            _add_metric(c_metrics, "points", data["points"][model])
        if isinstance(data.get("additivity", {}).get(model), Mapping):
            _flatten_numeric(data["additivity"][model], "additivity", c_metrics)
        for row in deletion_by_model.get(model, ()):
            k_val = int(row["k"])
            for field in ("shap_change", "random_change", "delta", "ci_low", "ci_high", "points"):
                _add_metric(c_metrics, f"deletion_k{k_val}_{field}", row.get(field))
        transfer_model = data.get("transfer", {}).get(model)
        if isinstance(transfer_model, Mapping) and isinstance(
            transfer_model.get("clusters"), Mapping
        ):
            _flatten_numeric(transfer_model["clusters"], "transfer_cluster", c_metrics)
        children.append(
            RunSpec(
                key=f"shap-faithfulness:{model}",
                run_name=f"{model} · SHAP faithfulness",
                adr="ADR 021",
                subset="FD001+FD003" if model in data.get("transfer", {}) else "FD001",
                family=str(model),
                variant=f"{model} · shap",
                protocol="repeat0_5folds_shap",
                official_test_opened=False,
                metrics=c_metrics,
                params={"model": model},
            )
        )
    return ExperimentSpec(
        experiment_name="shap-faithfulness",
        adr="ADR 021",
        subset="FD001+FD003",
        source_files=(path,),
        parent=parent,
        children=tuple(children),
    )


def _build_cost_ranking(metrics_root: Path) -> ExperimentSpec | SkippedExperiment:
    path = metrics_root / "FD001" / "cost_ranking.json"
    if not path.exists():
        return SkippedExperiment(
            experiment_name="cost-ranking-fd001",
            adr="ADR 022",
            subset="FD001",
            missing_files=(str(path),),
            reason="cost_ranking.json not present in local checkout",
        )
    data = _load_json(path)
    parent_metrics: dict[str, float] = {}
    _flatten_numeric(data.get("correlations", {}), "corr", parent_metrics)
    _flatten_numeric(data.get("timings", {}), "timings", parent_metrics)
    for row in data.get("sensitivity", []):
        lead = row.get("lead")
        ratio = row.get("ratio")
        _add_metric(parent_metrics, f"spread_L{lead}_r{ratio}", row.get("spread"))
    parent = RunSpec(
        key="cost-ranking-fd001:parent",
        run_name="ADR 022 cost-based model ranking (FD001)",
        adr="ADR 022",
        subset="FD001",
        family="all",
        variant="cost_ranking",
        protocol="repeat0_5folds_cost_grid",
        official_test_opened=False,
        metrics=parent_metrics,
        params=dict(data.get("settings", {})),
    )

    cells_by_model: dict[str, list[dict[str, Any]]] = {}
    for cell in data.get("sensitivity_cells", []):
        cells_by_model.setdefault(str(cell["model"]), []).append(cell)

    children: list[RunSpec] = []
    for row in data.get("primary", []):
        model = str(row["model"])
        feature_mode = str(row.get("feature_mode", ""))
        target = str(row.get("target", ""))
        variant = f"{model} · {feature_mode} · {target}".strip(" ·")
        c_metrics: dict[str, float] = {}
        _flatten_numeric(row, "primary", c_metrics)
        for cell in cells_by_model.get(model, ()):
            lead = int(cell["lead"])
            ratio = float(cell["ratio"])
            policy = str(cell["policy"])
            if ratio == 10.0 and policy in {"P2", "P4"}:
                prefix = f"{policy}_L{lead}_r10"
                for field in (
                    "cost_per_cycle",
                    "cost_ci_low",
                    "cost_ci_high",
                    "failures",
                    "wasted_life",
                    "fallback_share",
                    "gru_difference",
                    "gru_ci_low",
                    "gru_ci_high",
                ):
                    _add_metric(c_metrics, f"{prefix}_{field}", cell.get(field))
        children.append(
            RunSpec(
                key=f"cost-ranking-fd001:{model}",
                run_name=variant,
                adr="ADR 022",
                subset="FD001",
                family=model,
                variant=variant,
                protocol="repeat0_5folds_cost_grid",
                official_test_opened=False,
                metrics=c_metrics,
                params={"model": model, "feature_mode": feature_mode, "target": target},
            )
        )
    return ExperimentSpec(
        experiment_name="cost-ranking-fd001",
        adr="ADR 022",
        subset="FD001",
        source_files=(path,),
        parent=parent,
        children=tuple(children),
    )


def _build_decision_explanations(metrics_root: Path) -> ExperimentSpec | SkippedExperiment:
    path = metrics_root / "FD001" / "decision_explanations_summary.json"
    if not path.exists():
        return SkippedExperiment(
            experiment_name="decision-explanations",
            adr="ADR 023",
            subset="FD001+FD003",
            missing_files=(str(path),),
            reason="decision_explanations_summary.json not present in local checkout",
        )
    data = _load_json(path)
    parent_metrics: dict[str, float] = {}
    _flatten_numeric(
        data.get("gru_xgboost_overlap", {}),
        "overlap",
        parent_metrics,
        skip_keys=frozenset({"values"}),
    )
    _flatten_numeric(data.get("seconds", {}), "seconds", parent_metrics)
    parent = RunSpec(
        key="decision-explanations:parent",
        run_name="ADR 023 maintenance decision explanations",
        adr="ADR 023",
        subset="FD001+FD003",
        family="all",
        variant="decision_explanations_summary",
        protocol="repeat0_5folds_decision_explanations",
        official_test_opened=False,
        metrics=parent_metrics,
        params=dict(data.get("settings", {})),
    )
    children: list[RunSpec] = []
    for fam_key, stats in data.get("families", {}).items():
        parts = str(fam_key).split()
        subset = parts[0] if parts else "FD001"
        model = parts[1] if len(parts) > 1 else str(fam_key)
        c_metrics: dict[str, float] = {}
        _flatten_numeric(
            stats,
            "",
            c_metrics,
            skip_keys=frozenset({"values", "points", "no_decision", "failures"}),
        )
        _add_metric(c_metrics, "no_decision_count", len(stats.get("no_decision", [])))
        _add_metric(c_metrics, "failures_count", len(stats.get("failures", [])))
        children.append(
            RunSpec(
                key=f"decision-explanations:{fam_key}",
                run_name=f"{fam_key} · decision explanations",
                adr="ADR 023",
                subset=subset,
                family=model,
                variant=str(fam_key),
                protocol="repeat0_5folds_decision_explanations",
                official_test_opened=False,
                metrics=c_metrics,
                params={"family_key": fam_key},
            )
        )
    return ExperimentSpec(
        experiment_name="decision-explanations",
        adr="ADR 023",
        subset="FD001+FD003",
        source_files=(path,),
        parent=parent,
        children=tuple(children),
    )


def discover_experiments(
    metrics_root: Path | None = None,
) -> tuple[list[ExperimentSpec], list[SkippedExperiment]]:
    """Discover all available ADR 006-023 saved summaries and list missing ones."""
    root = metrics_root or (project_root() / "artifacts" / "metrics")
    builders: Sequence[ExperimentSpec | SkippedExperiment] = [
        _build_benchmark_card(root, "FD001", "benchmark-card-fd001", "ADR 006-010, 013-014, 019"),
        _build_day2_official_test(root),
        _build_cnn_diagnosis(root),
        _build_conformal_cv(
            root,
            experiment_name="conformal-v1-fd001",
            adr="ADR 011",
            cv_filename="conformal_cv.json",
            selection_filename="conformal_selection.json",
        ),
        _build_conformal_test(
            root,
            experiment_name="conformal-v1-official-test-fd001",
            adr="ADR 011",
            filename="day3_conformal_test.json",
            ledger_row="5",
        ),
        _build_benchmark_card(root, "FD003", "benchmark-card-fd003", "ADR 012"),
        _build_transfer(root),
        _build_zeroshot(
            root,
            experiment_name="zeroshot-v1-fd001",
            adr="ADR 013",
            filename="zeroshot_report.json",
            oracle_key="oracle_true_future_hi",
        ),
        _build_zeroshot(
            root,
            experiment_name="zeroshot-v2-fd001",
            adr="ADR 014",
            filename="zeroshot_report_v2.json",
            oracle_key="oracle_true_future_hi_v2",
        ),
        _build_opnorm(root, "FD002"),
        _build_opnorm(root, "FD004"),
        _build_conformal_cv(
            root,
            experiment_name="conformal-v2-fd001",
            adr="ADR 016",
            cv_filename="conformal_v2_cv.json",
            selection_filename="conformal_v2_selection.json",
        ),
        _build_conformal_test(
            root,
            experiment_name="conformal-v2-official-test-fd001",
            adr="ADR 016",
            filename="day4_conformal_test.json",
            ledger_row="6",
        ),
        _build_anomaly(root),
        _build_sensor_faults(root),
        _build_onset(root),
        _build_maintenance(root),
        _build_shap(root),
        _build_cost_ranking(root),
        _build_decision_explanations(root),
    ]
    specs: list[ExperimentSpec] = []
    skipped: list[SkippedExperiment] = []
    for item in builders:
        if isinstance(item, ExperimentSpec):
            specs.append(item)
        else:
            skipped.append(item)
    return specs, skipped


def _run_tags(
    spec: RunSpec,
    *,
    backfill_key: str,
    src_tags: Mapping[str, str],
    git_tags: Mapping[str, str],
    role: str,
) -> dict[str, str]:
    tags: dict[str, str] = {
        "source": "backfill",
        "backfill_schema_version": BACKFILL_SCHEMA_VERSION,
        "backfill_key": backfill_key,
        "run_role": role,
        "adr": spec.adr,
        "subset": spec.subset,
        "family": spec.family,
        "variant": spec.variant,
        "protocol": spec.protocol,
        "official_test_opened": "true" if spec.official_test_opened else "false",
    }
    tags.update(src_tags)
    tags.update(git_tags)
    tags.update(spec.extra_tags)
    return tags


def run_backfill(
    *,
    metrics_root: Path | None = None,
    tracking_uri: str | None = None,
    artifact_location: str | None = None,
    repo_root: Path | None = None,
) -> BackfillReport:
    """Backfill all available ADR 006-023 summaries idempotently and verify exact parity."""
    specs, skipped = discover_experiments(metrics_root=metrics_root)
    git_tags = git_metadata(repo_root=repo_root)

    runs_created = 0
    runs_reused = 0
    metrics_verified = 0
    mismatches: list[str] = []
    experiment_counts: dict[str, dict[str, int]] = {}

    for exp in specs:
        exp_id = ensure_experiment(
            exp.experiment_name,
            tracking_uri=tracking_uri,
            artifact_location=artifact_location,
            repo_root=repo_root,
        )
        src_tags, combined_sha = source_file_tags(exp.source_files, repo_root=repo_root)
        exp_created = 0
        exp_reused = 0

        parent_bkey = f"{exp.parent.key}::{combined_sha}"
        parent_id = find_run_by_tag(
            exp_id,
            "backfill_key",
            parent_bkey,
            tracking_uri=tracking_uri,
            repo_root=repo_root,
        )
        if parent_id is None:
            parent_id = create_logged_run(
                exp_id,
                exp.parent.run_name,
                tags=_run_tags(
                    exp.parent,
                    backfill_key=parent_bkey,
                    src_tags=src_tags,
                    git_tags=git_tags,
                    role="parent",
                ),
                params=exp.parent.params,
                metrics=exp.parent.metrics,
                tracking_uri=tracking_uri,
                repo_root=repo_root,
            )
            runs_created += 1
            exp_created += 1
        else:
            runs_reused += 1
            exp_reused += 1

        verified, run_mismatches = _verify_run_metrics(
            exp.experiment_name,
            exp.parent.run_name,
            parent_id,
            exp.parent.metrics,
            tracking_uri=tracking_uri,
            repo_root=repo_root,
        )
        metrics_verified += verified
        mismatches.extend(run_mismatches)

        for child in exp.children:
            child_bkey = f"{child.key}::{combined_sha}"
            child_id = find_run_by_tag(
                exp_id,
                "backfill_key",
                child_bkey,
                tracking_uri=tracking_uri,
                repo_root=repo_root,
            )
            if child_id is None:
                child_id = create_logged_run(
                    exp_id,
                    child.run_name,
                    tags=_run_tags(
                        child,
                        backfill_key=child_bkey,
                        src_tags=src_tags,
                        git_tags=git_tags,
                        role="child",
                    ),
                    params=child.params,
                    metrics=child.metrics,
                    parent_run_id=parent_id,
                    tracking_uri=tracking_uri,
                    repo_root=repo_root,
                )
                runs_created += 1
                exp_created += 1
            else:
                runs_reused += 1
                exp_reused += 1

            verified, run_mismatches = _verify_run_metrics(
                exp.experiment_name,
                child.run_name,
                child_id,
                child.metrics,
                tracking_uri=tracking_uri,
                repo_root=repo_root,
            )
            metrics_verified += verified
            mismatches.extend(run_mismatches)

        experiment_counts[exp.experiment_name] = {
            "created": exp_created,
            "reused": exp_reused,
            "total_runs": 1 + len(exp.children),
        }

    return BackfillReport(
        experiments_processed=len(specs),
        runs_created=runs_created,
        runs_reused=runs_reused,
        metrics_verified=metrics_verified,
        mismatches=tuple(mismatches),
        skipped=tuple(skipped),
        experiment_counts=experiment_counts,
    )


def _verify_run_metrics(
    experiment_name: str,
    run_name: str,
    run_id: str,
    expected: Mapping[str, float],
    *,
    tracking_uri: str | None = None,
    repo_root: Path | None = None,
) -> tuple[int, list[str]]:
    """Verify every logged metric equals its verbatim source value with zero diff."""
    actual = read_run_metrics(run_id, tracking_uri=tracking_uri, repo_root=repo_root)
    mismatches: list[str] = []
    verified = 0
    for key, expected_val in expected.items():
        if key not in actual:
            mismatches.append(f"{experiment_name} / {run_name}: missing metric {key}")
            continue
        diff = abs(actual[key] - expected_val)
        if diff != 0.0:
            mismatches.append(
                f"{experiment_name} / {run_name} / {key}: "
                f"expected={expected_val!r} actual={actual[key]!r} diff={diff!r}"
            )
        else:
            verified += 1
    return verified, mismatches
