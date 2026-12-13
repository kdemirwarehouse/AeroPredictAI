"""Run the ADR 011 cross-conformal evaluation on saved OOF predictions and write its outputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from aeropredict.config import DataConfig
from aeropredict.evaluation.conformal import (
    BANDS,
    COVERAGE_TOLERANCE,
    LEVELS,
    METHODS,
    METHODS_V2,
    cross_conformal_fold_metrics,
    make_calibration,
    save_calibration,
    select_method,
    select_method_v2,
    summarize_folds,
)

# (model, feature_mode, target) of each candidate scored; selection uses GRU only.
CANDIDATES = {
    "gru": ("gru", "window", "piecewise"),
    "lstm": ("lstm", "window", "piecewise"),
    "mlp": ("mlp", "window", "piecewise"),
    "xgboost": ("xgboost", "temporal", "piecewise"),
}
SELECTION_MODEL = "gru"
SELECTION_FILE = "conformal_selection.json"
SELECTION_FILE_V2 = "conformal_v2_selection.json"
CALIBRATION_FILE = "day2_selected_conformal.json"
CALIBRATION_FILE_M1 = "day2_selected_conformal_m1.json"


def load_oof(directory: Path) -> pd.DataFrame:
    """Read the saved cutoff-level OOF predictions (Parquet or CSV)."""
    for suffix, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        path = directory / f"cv_predictions{suffix}"
        if path.is_file():
            return reader(path)
    raise FileNotFoundError("Run scripts/evaluate_cv.py first: no cv_predictions file found")


def candidate_oof(oof: pd.DataFrame, key: tuple[str, str, str]) -> pd.DataFrame:
    """Rows of one candidate."""
    model, mode, target = key
    rows = oof[(oof["model"] == model) & (oof["feature_mode"] == mode) & (oof["target"] == target)]
    if rows.empty:
        raise ValueError(f"No OOF predictions for {key}")
    return rows


def _pair(cell: pd.DataFrame, band: str, field: str, scale: float = 1.0) -> str:
    """Format ``mean ± std`` of one metric of a band, optionally scaled (for percentages)."""
    row = cell.loc[band]
    return f"{row[field] * scale:.1f} ± {row[field + '_std'] * scale:.1f}"


def markdown_report(results: dict, selection: dict) -> str:
    """Render the CV tables (coverage, width, dangerous side) as Markdown."""
    lines = [
        "# Conformal prediction intervals · cross-validation",
        "",
        "Cross-conformal calibration from the other folds of the same repeat (ADR 011). Mean ± std "
        "over 15 folds. Coverage, width, and dangerous-side rate (true RUL below the lower bound) "
        "on cutoffs with true RUL ≤ 150; other bands are reported separately.",
        "",
        f"Selected method (GRU only): **{selection['selected']}** ({selection['reason']}).",
        "",
    ]
    for name, block in results.items():
        table = pd.DataFrame(block)
        lines += [f"## {name}", ""]
        lines += [
            "| Method | Level | Coverage ≤150 | Width ≤150 | Danger ≤150 | Width 0–80 | Cover 0–30 | Cover 30–80 | Cover 80–150 | Cover 150+ |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for method in METHODS:
            for level in LEVELS:
                part = table[(table["method"] == method) & (table["level"] == level)]
                cell = part.set_index("band")

                lines.append(
                    f"| {method} | {level:.0%} | {_pair(cell, 'le150', 'coverage', 100)}% | "
                    f"{_pair(cell, 'le150', 'width')} | {_pair(cell, 'le150', 'danger', 100)}% | "
                    f"{_pair(cell, '0-80', 'width')} | {cell.loc['0-30', 'coverage'] * 100:.1f}% | "
                    f"{cell.loc['30-80', 'coverage'] * 100:.1f}% | "
                    f"{cell.loc['80-150', 'coverage'] * 100:.1f}% | "
                    f"{cell.loc['150+', 'coverage'] * 100:.1f}% |"
                )
        lines.append("")
    lines += [
        "## Selection (GRU)",
        "",
        f"Eligible: coverage within ±{COVERAGE_TOLERANCE * 100:.0f} points at both levels. "
        f"Width compared over true RUL 0–80 at {selection['primary_level']:.0%}.",
        "",
        "| Method | Coverage deviation (80% / 90%) | Eligible | Width 0–80 @90% |",
        "| --- | --- | --- | ---: |",
    ]
    for row in selection["candidates"]:
        dev = row["coverage_deviation"]
        lines.append(
            f"| {row['method']} | {dev[0.8] * 100:+.1f} / {dev[0.9] * 100:+.1f} points | "
            f"{'yes' if row['eligible'] else 'no'} | {row['width_0_80_at_primary_level']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def run_conformal_cv(data: DataConfig) -> dict:
    """Evaluate every candidate, select the method on GRU, and save the outputs.

    Writes ``conformal_cv.json``, ``conformal_cv.md``, and ``conformal_selection.json`` to the
    metrics folder and ``day2_selected_conformal.json`` (calibration for the selected GRU) next
    to the Day 2 bundle. The official test is not touched.
    """
    directory = data.metrics_dir()
    oof = load_oof(directory)
    results, fold_tables = {}, {}
    for name, key in CANDIDATES.items():
        folds = cross_conformal_fold_metrics(candidate_oof(oof, key))
        fold_tables[name] = folds
        results[name] = json.loads(summarize_folds(folds).to_json(orient="records"))
    selection = select_method(summarize_folds(fold_tables[SELECTION_MODEL]))
    selection["selection_model"] = SELECTION_MODEL
    selection["bands"] = {band: list(map(float, span)) for band, span in BANDS.items()}
    selection["bands"] = {
        k: [v[0], None if np.isinf(v[1]) else v[1]] for k, v in selection["bands"].items()
    }
    (directory / "conformal_cv.json").write_text(
        json.dumps({"selection_model": SELECTION_MODEL, "results": results}, indent=1),
        encoding="utf-8",
    )
    (directory / SELECTION_FILE).write_text(
        json.dumps(selection, indent=1, default=str), encoding="utf-8"
    )
    (directory / "conformal_cv.md").write_text(
        markdown_report(results, selection), encoding="utf-8"
    )
    gru = candidate_oof(oof, CANDIDATES[SELECTION_MODEL])
    save_calibration(
        data.models_dir() / "day2_selected_conformal.json",
        make_calibration(gru["predicted_rul"], gru["true_rul"], gru["unit_id"].to_numpy()),
        selection["selected"],
        {"source": "GRU out-of-fold predictions, all repeats (ADR 011)"},
    )
    return selection


def markdown_report_v2(results: dict, selection: dict) -> str:
    """Render the ADR 016 CV tables: coverage, width, and dangerous side by band, per model."""
    lines = [
        "# Conformal prediction intervals v2 · cross-validation",
        "",
        "ADR 016. Same CV+ calibration as ADR 011; mean over 15 folds. Overall columns use cutoffs "
        "with true RUL ≤ 150. Per band: coverage % / width / dangerous side %.",
        "",
        f"Selected method (GRU only): **{selection['selected']}** ({selection['reason']}).",
        "",
    ]
    bands = ("0-30", "30-80", "80-150")
    for name, block in results.items():
        cells = pd.DataFrame(block)
        lines += [
            f"## {name}",
            "",
            "| Method | Level | Coverage ≤150 | Width ≤150 | Danger ≤150 | "
            + " | ".join(f"RUL {b}" for b in bands)
            + " |",
            "| --- | ---: | ---: | ---: | ---: |" + " ---: |" * len(bands),
        ]
        for method in METHODS_V2:
            for level in LEVELS:
                cell = cells[(cells["method"] == method) & (cells["level"] == level)].set_index(
                    "band"
                )
                per_band = " | ".join(
                    f"{cell.loc[b, 'coverage'] * 100:.1f} / {cell.loc[b, 'width']:.1f} / "
                    f"{cell.loc[b, 'danger'] * 100:.1f}"
                    for b in bands
                )
                lines.append(
                    f"| {method} | {level:.0%} | {_pair(cell, 'le150', 'coverage', 100)}% | "
                    f"{_pair(cell, 'le150', 'width')} | {_pair(cell, 'le150', 'danger', 100)}% | "
                    f"{per_band} |"
                )
        lines.append("")
    lines += [
        "## Selection (GRU)",
        "",
        "Rules in order: coverage within ±2 points at 80% and 90%; dangerous side at 90% at most "
        "1 point above M1; width at 90% over true RUL 0–30 at least 10% below M1; ties within 2% "
        "go to the simpler method.",
        "",
        "| Method | Coverage deviation (80% / 90%) | Valid | Danger @90% | Safe | "
        "Width 0–30 @90% | Narrower than M1 | Passes |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for row in selection["candidates"]:
        dev = row["coverage_deviation"]
        lines.append(
            f"| {row['method']} | {dev[0.8] * 100:+.1f} / {dev[0.9] * 100:+.1f} points | "
            f"{'yes' if row['valid'] else 'no'} | {row['danger_at_primary_level'] * 100:.1f}% | "
            f"{'yes' if row['safe'] else 'no'} | {row['width_0_30_at_primary_level']:.1f} | "
            f"{row['narrowing_vs_m1'] * 100:+.1f}% | {'yes' if row['passes'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"


def run_conformal_v2_cv(data: DataConfig) -> dict:
    """Evaluate the ADR 016 candidates, select on GRU, and save the outputs.

    Writes ``conformal_v2_cv.json``, ``conformal_v2_cv.md``, and ``conformal_v2_selection.json``
    to the metrics folder. Next to the Day 2 bundle it writes the GRU calibration twice: the M1
    file ``day2_selected_conformal_m1.json`` (always kept) and ``day2_selected_conformal.json``
    carrying the selected method's name. The official test is not touched.
    """
    directory = data.metrics_dir()
    oof = load_oof(directory)
    results, tables = {}, {}
    for name, key in CANDIDATES.items():
        folds = cross_conformal_fold_metrics(candidate_oof(oof, key), methods=METHODS_V2)
        tables[name] = summarize_folds(folds)
        results[name] = json.loads(tables[name].to_json(orient="records"))
    selection = select_method_v2(tables[SELECTION_MODEL])
    selection["selection_model"] = SELECTION_MODEL
    (directory / "conformal_v2_cv.json").write_text(
        json.dumps({"selection_model": SELECTION_MODEL, "results": results}, indent=1),
        encoding="utf-8",
    )
    (directory / SELECTION_FILE_V2).write_text(
        json.dumps(selection, indent=1, default=str), encoding="utf-8"
    )
    (directory / "conformal_v2_cv.md").write_text(
        markdown_report_v2(results, selection), encoding="utf-8"
    )
    gru = candidate_oof(oof, CANDIDATES[SELECTION_MODEL])
    calibration = make_calibration(gru["predicted_rul"], gru["true_rul"], gru["unit_id"].to_numpy())
    note = {"source": "GRU out-of-fold predictions, all repeats (ADR 011, ADR 016)"}
    save_calibration(data.models_dir() / CALIBRATION_FILE_M1, calibration, METHODS_V2[0], note)
    save_calibration(data.models_dir() / CALIBRATION_FILE, calibration, selection["selected"], note)
    return selection
