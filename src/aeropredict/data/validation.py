"""Validate observation schemas and audit per-engine trajectory integrity."""

import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype, is_numeric_dtype

from aeropredict.config import DataConfig
from aeropredict.data.ingestion import COLUMNS, KEYS, SENSORS, SUBSETS
from aeropredict.utils.logger import write_json

LOGGER = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    """Detailed diagnostics and blocking issues for a train/test pair."""

    splits: dict[str, dict]
    errors: list[str]


def _inspect(frame: pd.DataFrame, expected_engines: int) -> tuple[dict, list[str]]:
    errors = []
    summary = {
        "shape": list(frame.shape),
        "dtypes": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_values": int(frame.isna().sum().sum()),
    }
    if tuple(frame.columns) != COLUMNS:
        return summary, ["Expected the 26 canonical columns in order"]
    if frame.empty:
        errors.append("No observations")
    bad_types = [
        name
        for name in COLUMNS
        if not (is_integer_dtype(frame[name]) if name in KEYS else is_numeric_dtype(frame[name]))
    ]
    if bad_types:
        return summary, [*errors, f"Unexpected data types: {bad_types}"]

    summary["infinite_values"] = int(np.isinf(frame.to_numpy(dtype=float, na_value=np.nan)).sum())
    summary["duplicate_rows"] = int(frame.duplicated().sum())
    summary["duplicate_engine_cycles"] = int(frame.duplicated(list(KEYS)).sum())
    for check in ("missing_values", "infinite_values", "duplicate_rows", "duplicate_engine_cycles"):
        if summary[check]:
            errors.append(f"{check}: {summary[check]}")
    if frame[list(KEYS)].isna().any().any():
        return summary, errors

    groups = frame.groupby("unit_id", sort=True)["cycle"]
    engine_summary = groups.agg(observations="size", min_cycle="min", max_cycle="max")
    delta = groups.diff()
    bad_order = sorted(frame.loc[delta.le(0), "unit_id"].unique().tolist())
    noncontinuous = sorted(
        set(
            frame.loc[delta.notna() & delta.ne(1), "unit_id"].tolist()
            + engine_summary.index[engine_summary["min_cycle"].ne(1)].tolist()
        )
    )
    summary["engine_count"] = len(engine_summary)
    summary["engines"] = engine_summary.reset_index().to_dict(orient="records")
    summary["out_of_order_engines"] = bad_order
    summary["noncontinuous_engines"] = noncontinuous
    variances = frame[list(SENSORS)].replace([np.inf, -np.inf], np.nan).var(ddof=0)
    summary["sensor_variances"] = {
        name: float(value) if np.isfinite(value) else None for name, value in variances.items()
    }
    if engine_summary.index.tolist() != list(range(1, expected_engines + 1)):
        errors.append(f"Expected engine identifiers 1 through {expected_engines}")
    if bad_order:
        errors.append(f"Cycles out of order for engines {bad_order}")
    if noncontinuous:
        errors.append(f"Cycles must be consecutive from 1 for engines {noncontinuous}")
    return summary, errors


def validate_observations(frame: pd.DataFrame, expected_engines: int) -> None:
    """Reject malformed observation data when a single official split is needed."""
    _, errors = _inspect(frame, expected_engines)
    if errors:
        raise ValueError("; ".join(errors))


def validate_dataset(
    train: pd.DataFrame, test: pd.DataFrame, labels: pd.DataFrame, subset: str
) -> ValidationReport:
    """Validate both splits, then verify schema compatibility and label coverage."""
    expected_train, expected_test = SUBSETS[subset]
    train_summary, train_errors = _inspect(train, expected_train)
    test_summary, test_errors = _inspect(test, expected_test)
    errors = [f"train: {issue}" for issue in train_errors]
    errors.extend(f"test: {issue}" for issue in test_errors)
    if not train.dtypes.equals(test.dtypes):
        errors.append("Train and test schemas differ")
    if (
        tuple(labels.columns) != ("unit_id", "rul")
        or "unit_id" not in test
        or labels["unit_id"].duplicated().any()
        or set(labels["unit_id"]) != set(test["unit_id"].unique())
        or not is_integer_dtype(labels["rul"])
        or labels["rul"].isna().any()
        or labels["rul"].lt(0).any()
    ):
        errors.append("Official terminal labels must cover each test engine once")
    test_summary["terminal_label_count"] = len(labels)
    return ValidationReport({"train": train_summary, "test": test_summary}, errors)


def save_validation_report(report: ValidationReport, config: DataConfig) -> None:
    """Persist structured diagnostics and a readable Markdown summary."""
    path = config.metrics_dir()
    write_json(path / "validation.json", asdict(report))
    status = "FAILED" if report.errors else "PASSED"
    lines = [f"# {config.subset} data validation", "", f"Status **{status}**.", ""]
    lines.extend(f"- {error}" for error in report.errors)
    for split, details in report.splits.items():
        lines.extend(["", f"## {split.title()}", "", "| Check | Result |", "| --- | --- |"])
        for name, value in details.items():
            if name not in {"dtypes", "engines", "sensor_variances"}:
                lines.append(f"| {name.replace('_', ' ').title()} | {value} |")
        if details.get("engines"):
            lengths = [row["max_cycle"] for row in details["engines"]]
            lines.append(f"| Max cycle per engine (min / max) | {min(lengths)} / {max(lengths)} |")
        LOGGER.info(
            "Validated split",
            extra={
                "details": {
                    "subset": config.subset,
                    "split": split,
                    "status": status,
                    **{
                        key: value
                        for key, value in details.items()
                        if key not in {"dtypes", "engines"}
                    },
                }
            },
        )
    lines.extend(["", "See validation.json for every engine and sensor variance.", ""])
    (path / "validation.md").write_text("\n".join(lines), encoding="utf-8")
