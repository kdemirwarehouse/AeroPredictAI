"""ADR 019 reports: the pre-analysis of the onset caps and the fixed-versus-onset comparison.

The pre-analysis runs the onset detector on the fitting engines of every CV fold and trains no
RUL model. The comparison reads saved ``cv_predictions`` only. No official test file is read.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from aeropredict.anomaly.onset import CAP_RANGE, FALLBACK_CAP, fitting_health_scores, onset_caps
from aeropredict.config import DataConfig, ProtocolConfig, TrainingConfig
from aeropredict.data.ingestion import SUBSETS, load_observations, raw_paths
from aeropredict.data.preprocessing import add_training_rul
from aeropredict.data.validation import validate_observations
from aeropredict.evaluation.benchmark import (
    FOLD,
    _json_default,
    _metrics_from_totals,
    assign_band,
    band_labels,
    bootstrap_totals,
    engine_stats,
    fold_metrics,
    load_predictions,
    resample_counts,
    restrict_to_common_folds,
    select_main,
)
from aeropredict.evaluation.conformal import LEVELS, cross_conformal_fold_metrics, summarize_folds
from aeropredict.evaluation.cross_validation import protocol_folds

HIST_EDGES = tuple(range(80, 201, 10))  # bins [80, 90), ..., [190, 200]
CAPS_FILE = "onset_caps_preanalysis.csv"
EXAMPLES_FILE = "onset_example_trajectories.csv"
METHOD = "m4_normalized"


def _training_frame(data: DataConfig, config: TrainingConfig) -> pd.DataFrame:
    """Labelled official training engines (the test files are never opened)."""
    raw = load_observations(raw_paths(data.raw_dir, data.subset)[0])
    validate_observations(raw, SUBSETS[data.subset][0])
    return add_training_rul(raw, config.rul_cap)


def collect_caps(train: pd.DataFrame, config: TrainingConfig) -> tuple[pd.DataFrame, float]:
    """Caps of every (repeat, fold, fitting engine) and the total detector time in seconds."""
    tables, started = [], time.perf_counter()
    for fold in protocol_folds(train, config):
        caps = onset_caps(fold.fitting, config)
        tables.append(caps.assign(repeat=fold.repeat, fold=fold.fold))
    return pd.concat(tables, ignore_index=True), time.perf_counter() - started


def example_trajectories(train: pd.DataFrame, config: TrainingConfig) -> pd.DataFrame:
    """Health scores, onset, and caps of the fitting engines of repeat 0, fold 0 (for figures)."""
    fold = next(iter(protocol_folds(train, config)))
    scores = fitting_health_scores(fold.fitting, config)
    caps = onset_caps(fold.fitting, config)
    merged = scores.merge(caps, on="unit_id", how="left")
    return merged.assign(repeat=fold.repeat, fold=fold.fold)


def _quantiles(values: pd.Series) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "p10": float(values.quantile(0.10)),
        "p90": float(values.quantile(0.90)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def summarize_caps(caps: pd.DataFrame) -> dict:
    """Distribution of the caps, how often the rules fired, and links to lifetime (ADR 019)."""
    low, high = CAP_RANGE
    cap = caps["cap"]
    counts, _ = np.histogram(cap[caps["alarmed"]], bins=[*HIST_EDGES[:-1], HIST_EDGES[-1] + 1e-9])
    per_engine = caps.groupby("unit_id").agg(
        lifetime=("lifetime", "first"), mean_cap=("cap", "mean"), cap_std=("cap", "std")
    )
    pooled = spearmanr(caps["lifetime"], cap)
    engine = spearmanr(per_engine["lifetime"], per_engine["mean_cap"])
    alarmed = caps[caps["alarmed"]]
    return {
        "rows": int(len(caps)),
        "folds": int(caps.groupby(["repeat", "fold"]).ngroups),
        "engines": int(caps["unit_id"].nunique()),
        "never_alarmed": int((~caps["alarmed"]).sum()),
        "clipped_low": int((alarmed["onset_rul"] < low).sum()),
        "clipped_high": int((alarmed["onset_rul"] > high).sum()),
        "inside_range": int(alarmed["onset_rul"].between(low, high).sum()),
        "cap_below_125": int((cap < FALLBACK_CAP).sum()),
        "cap_equal_125": int((cap == FALLBACK_CAP).sum()),
        "cap_above_125": int((cap > FALLBACK_CAP).sum()),
        "histogram_edges": list(HIST_EDGES),
        "histogram_counts_alarmed": [int(c) for c in counts],
        "cap": _quantiles(cap),
        "cap_minus_125": _quantiles(cap - FALLBACK_CAP),
        "onset_rul_unclipped": _quantiles(alarmed["onset_rul"].astype(float)),
        "spearman_cap_vs_lifetime": {
            "rows": [float(pooled.statistic), float(pooled.pvalue)],
            "engine_mean_cap": [float(engine.statistic), float(engine.pvalue)],
        },
        "cap_std_across_folds_mean": float(per_engine["cap_std"].mean()),
        "onset_cycle": _quantiles(alarmed["onset_cycle"].astype(float)),
        "lifetime": _quantiles(per_engine["lifetime"].astype(float)),
    }


def render_preanalysis(summary: dict, seconds: float) -> str:
    """Markdown of the pre-analysis for ADR 019."""
    s = summary
    rows = s["rows"]
    lines = [
        "# ADR 019 pre-analysis: engine caps from onset",
        "",
        f"{s['folds']} folds × fitting engines = {rows} (fold, engine) caps over {s['engines']} "
        f"engines; the onset detector took {seconds:.0f} s in total. No RUL model was trained.",
        "",
        f"- Never alarmed (cap {FALLBACK_CAP}): {s['never_alarmed']} ({s['never_alarmed'] / rows:.1%})",
        f"- Onset RUL below {CAP_RANGE[0]}, clipped up to {CAP_RANGE[0]}: {s['clipped_low']} "
        f"({s['clipped_low'] / rows:.1%})",
        f"- Onset RUL above {CAP_RANGE[1]}, clipped down to {CAP_RANGE[1]}: {s['clipped_high']} "
        f"({s['clipped_high'] / rows:.1%})",
        f"- Inside [{CAP_RANGE[0]}, {CAP_RANGE[1]}]: {s['inside_range']} "
        f"({s['inside_range'] / rows:.1%})",
        f"- Cap below / equal to / above {FALLBACK_CAP}: {s['cap_below_125']} / "
        f"{s['cap_equal_125']} / {s['cap_above_125']}",
        "",
        "| Quantity | mean | median | 10th | 90th | min | max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key in (
        ("cap", "cap"),
        (f"cap − {FALLBACK_CAP}", "cap_minus_125"),
        ("onset RUL before clipping (alarmed)", "onset_rul_unclipped"),
        ("onset cycle (alarmed)", "onset_cycle"),
        ("engine lifetime", "lifetime"),
    ):
        q = s[key]
        lines.append(
            f"| {label} | {q['mean']:.1f} | {q['median']:.1f} | {q['p10']:.1f} | {q['p90']:.1f} "
            f"| {q['min']:.0f} | {q['max']:.0f} |"
        )
    rho, p = s["spearman_cap_vs_lifetime"]["rows"]
    rho_e, p_e = s["spearman_cap_vs_lifetime"]["engine_mean_cap"]
    lines += [
        "",
        f"Spearman, cap against lifetime: {rho:.3f} (p = {p:.1e}) over all rows; "
        f"{rho_e:.3f} (p = {p_e:.1e}) on each engine's mean cap over folds. "
        f"Mean per-engine standard deviation of the cap across folds: "
        f"{s['cap_std_across_folds_mean']:.1f} cycles.",
        "",
        "Histogram of the caps of alarmed engines (bin start, count):",
        "",
        "| " + " | ".join(str(e) for e in s["histogram_edges"][:-1]) + " |",
        "| " + " | ".join("---:" for _ in s["histogram_edges"][:-1]) + " |",
        "| " + " | ".join(str(c) for c in s["histogram_counts_alarmed"]) + " |",
    ]
    return "\n".join(lines) + "\n"


def run_preanalysis(data: DataConfig, config: TrainingConfig) -> dict:
    """Compute and write the pre-analysis files into the subset's metrics directory."""
    train = _training_frame(data, config)
    caps, seconds = collect_caps(train, config)
    summary = summarize_caps(caps)
    output = data.metrics_dir()
    output.mkdir(parents=True, exist_ok=True)
    caps.to_csv(output / CAPS_FILE, index=False)
    example_trajectories(train, config).to_csv(output / EXAMPLES_FILE, index=False)
    payload = {"summary": summary, "seconds": seconds}
    (output / "onset_caps_preanalysis.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (output / "onset_caps_preanalysis.md").write_text(
        render_preanalysis(summary, seconds), encoding="utf-8"
    )
    return payload


def metrics_path(data: DataConfig, name: str) -> Path:
    """Path of an ADR 019 output file."""
    return data.metrics_dir() / name


FAMILIES: dict[str, tuple[tuple[str, str, str], tuple[str, str, str]]] = {
    "XGBoost temporal": (
        ("xgboost", "temporal", "piecewise"),
        ("xgboost_temporal_onset", "temporal", "onset"),
    ),
    "MLP": (("mlp", "window", "piecewise"), ("mlp_onset", "window", "onset")),
    "GRU": (("gru", "window", "piecewise"), ("gru_onset", "window", "onset")),
}
CONFORMAL_BANDS = ("le150", "0-30", "30-80", "80-150")
REPORT_JSON = "onset_report.json"
REPORT_MD = "onset_report.md"


def _rows(predictions: pd.DataFrame, key: tuple[str, str, str]) -> pd.DataFrame:
    model, mode, target = key
    mask = (
        predictions["model"].eq(model)
        & predictions["feature_mode"].eq(mode)
        & predictions["target"].eq(target)
    )
    return predictions.loc[mask]


def _paired_rmse(
    pair: pd.DataFrame, fixed_model: str, onset_model: str, protocol: ProtocolConfig, seed: int
) -> dict[str, float]:
    """Pooled RMSE of both candidates and the paired engine-bootstrap difference (onset - fixed).

    Both candidates score identical cutoffs, so resampling whole engines pairs them.
    """
    candidates, stats = engine_stats(pair)
    index = {model: i for i, model in enumerate(candidates["model"])}
    counts = resample_counts(stats.shape[1], protocol.bootstrap_resamples, seed)
    boot = _metrics_from_totals(bootstrap_totals(stats, counts))["rmse"]
    pooled = _metrics_from_totals(stats.sum(axis=1))["rmse"]
    difference = boot[index[onset_model]] - boot[index[fixed_model]]
    low, high = np.nanpercentile(difference, [2.5, 97.5])
    fixed_ci = np.nanpercentile(boot[index[fixed_model]], [2.5, 97.5])
    onset_ci = np.nanpercentile(boot[index[onset_model]], [2.5, 97.5])
    return {
        "rmse_fixed": float(pooled[index[fixed_model]]),
        "rmse_onset": float(pooled[index[onset_model]]),
        "fixed_ci": [float(fixed_ci[0]), float(fixed_ci[1])],
        "onset_ci": [float(onset_ci[0]), float(onset_ci[1])],
        "diff": float(pooled[index[onset_model]] - pooled[index[fixed_model]]),
        "ci_low": float(low),
        "ci_high": float(high),
        "engines": int(stats.shape[1]),
        "n": int(stats[0, :, 0].sum()),
    }


def compare_family(
    predictions: pd.DataFrame,
    fixed_key: tuple[str, str, str],
    onset_key: tuple[str, str, str],
    protocol: ProtocolConfig,
    seed: int,
) -> dict:
    """Fixed 125 against onset caps for one family on their common folds."""
    pair = pd.concat([_rows(predictions, fixed_key), _rows(predictions, onset_key)])
    if _rows(predictions, onset_key).empty or _rows(predictions, fixed_key).empty:
        raise ValueError(f"Missing predictions for {fixed_key} or {onset_key}")
    pair, folds, _ = restrict_to_common_folds(pair)
    limit = protocol.selection_max_rul
    fixed_model, onset_model = fixed_key[0], onset_key[0]
    main = select_main(pair, limit)
    result: dict = {
        "folds": int(folds),
        "limit": limit,
        "main": _paired_rmse(main, fixed_model, onset_model, protocol, seed),
    }
    per_fold = fold_metrics(main).pivot_table(index=FOLD, columns="model", values="rmse")
    for label, model in (("fixed", fixed_model), ("onset", onset_model)):
        result[f"fold_rmse_{label}"] = [float(per_fold[model].mean()), float(per_fold[model].std())]
    result["folds_onset_better"] = int((per_fold[onset_model] < per_fold[fixed_model]).sum())
    labelled = pair.assign(
        band=assign_band(pair["true_rul"], limit),
        error=pair["predicted_rul"] - pair["true_rul"],
    )
    bands = {}
    for band in band_labels(limit):
        part = labelled.loc[labelled["band"].eq(band)]
        entry = _paired_rmse(part, fixed_model, onset_model, protocol, seed)
        for label, model in (("fixed", fixed_model), ("onset", onset_model)):
            entry[f"bias_{label}"] = float(part.loc[part["model"].eq(model), "error"].mean())
        bands[band] = entry
    result["bands"] = bands
    return result


def conformal_comparison(
    predictions: pd.DataFrame,
    fixed_key: tuple[str, str, str],
    onset_key: tuple[str, str, str],
) -> dict:
    """ADR 016 M4 intervals recomputed in CV for fixed and onset predictions (common folds)."""
    pair = pd.concat([_rows(predictions, fixed_key), _rows(predictions, onset_key)])
    pair, folds, _ = restrict_to_common_folds(pair)
    out: dict = {"folds": int(folds)}
    for label, key in (("fixed", fixed_key), ("onset", onset_key)):
        oof = pair.loc[pair["model"].eq(key[0])]
        metrics = cross_conformal_fold_metrics(oof, methods=(METHOD,), levels=LEVELS)
        table = summarize_folds(metrics)
        out[label] = {
            f"{level:g}": {
                band: {
                    field: float(row[field].iloc[0])
                    for field in ("coverage", "width", "danger", "n")
                }
                for band in CONFORMAL_BANDS
                for row in [table[(table["level"] == level) & (table["band"] == band)]]
                if len(row)
            }
            for level in LEVELS
        }
    return out


def caps_consistency(data: DataConfig) -> dict:
    """Check the caps written by ``run_cv`` against the pre-analysis (same function, same folds)."""
    cv_path, pre_path = metrics_path(data, "onset_caps_cv.csv"), metrics_path(data, CAPS_FILE)
    if not (cv_path.is_file() and pre_path.is_file()):
        return {"checked": False}
    keys = ["repeat", "fold", "unit_id"]
    merged = pd.read_csv(cv_path).merge(pd.read_csv(pre_path), on=keys, suffixes=("_cv", "_pre"))
    return {
        "checked": True,
        "rows_compared": int(len(merged)),
        "max_abs_cap_difference": float((merged["cap_cv"] - merged["cap_pre"]).abs().max()),
    }


def run_report(data: DataConfig, config: TrainingConfig) -> str:
    """Compare fixed and onset labels per family and write ``onset_report.{json,md}``."""
    predictions = load_predictions(data.metrics_dir())
    protocol, seed = config.protocol, config.seed
    families = {}
    for name, (fixed_key, onset_key) in FAMILIES.items():
        if _rows(predictions, onset_key).empty:
            continue
        families[name] = compare_family(predictions, fixed_key, onset_key, protocol, seed)
    report: dict = {
        "label": "engine caps from onset (ADR 019); difference = onset - fixed",
        "families": families,
        "caps_consistency": caps_consistency(data),
    }
    gru_fixed, gru_onset = FAMILIES["GRU"]
    if "GRU" in families:
        report["gru_conformal_m4"] = conformal_comparison(predictions, gru_fixed, gru_onset)
    directory = data.metrics_dir()
    (directory / REPORT_JSON).write_text(
        json.dumps(report, indent=2, default=_json_default), encoding="utf-8"
    )
    markdown = render_report(report)
    (directory / REPORT_MD).write_text(markdown, encoding="utf-8")
    return markdown


def render_report(report: dict) -> str:
    """Markdown of the comparison tables."""
    lines = [
        "# ADR 019: fixed cap 125 against engine caps from onset",
        "",
        "RMSE in cycles on cutoffs with true RUL <= 150, pooled, on the folds both candidates "
        "share. Difference = onset - fixed with a 95% paired engine-bootstrap interval "
        "(negative: onset helps).",
        "",
        "| Family | Folds | Fixed RMSE | Onset RMSE | Difference [95% CI] | Fold mean +- std "
        "(fixed / onset) | Folds onset better |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for name, f in report["families"].items():
        m = f["main"]
        ff, fo = f["fold_rmse_fixed"], f["fold_rmse_onset"]
        lines.append(
            f"| {name} | {f['folds']} | {m['rmse_fixed']:.2f} | {m['rmse_onset']:.2f} "
            f"| {m['diff']:+.2f} [{m['ci_low']:+.2f}, {m['ci_high']:+.2f}] "
            f"| {ff[0]:.2f} +- {ff[1]:.2f} / {fo[0]:.2f} +- {fo[1]:.2f} "
            f"| {f['folds_onset_better']} of {f['folds']} |"
        )
    lines += [
        "",
        "## By true RUL band",
        "",
        "RMSE fixed -> onset (difference [95% CI]) and bias fixed -> onset "
        "(predicted - true; negative: too early).",
        "",
    ]
    for name, f in report["families"].items():
        lines += [
            f"### {name}",
            "",
            "| Band | n | RMSE fixed | RMSE onset | Difference [95% CI] | Bias fixed | Bias onset |",
            "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
        ]
        for band, b in f["bands"].items():
            lines.append(
                f"| {band} | {b['n']} | {b['rmse_fixed']:.1f} | {b['rmse_onset']:.1f} "
                f"| {b['diff']:+.1f} [{b['ci_low']:+.1f}, {b['ci_high']:+.1f}] "
                f"| {b['bias_fixed']:+.1f} | {b['bias_onset']:+.1f} |"
            )
        lines.append("")
    conformal = report.get("gru_conformal_m4")
    if conformal:
        lines += [
            "## GRU M4 conformal intervals recomputed in CV (ADR 016)",
            "",
            f"Calibration from the other folds of the same repeat; {conformal['folds']} common "
            "folds. Cells: coverage % / mean width / dangerous side %.",
            "",
            "| Level | Labels | RUL <= 150 | 0-30 | 30-80 | 80-150 |",
            "| ---: | --- | --- | --- | --- | --- |",
        ]
        for level in ("0.9", "0.8"):
            for label in ("fixed", "onset"):
                cells = []
                for band in CONFORMAL_BANDS:
                    c = conformal[label][level].get(band)
                    cells.append(
                        "-"
                        if c is None
                        else f"{c['coverage'] * 100:.1f} / {c['width']:.1f} / {c['danger'] * 100:.1f}"
                    )
                lines.append(f"| {level} | {label} | " + " | ".join(cells) + " |")
        lines.append("")
    check = report["caps_consistency"]
    if check.get("checked"):
        lines.append(
            f"Cap check: {check['rows_compared']} (fold, engine) caps written by the CV run "
            f"differ from the pre-analysis by at most {check['max_abs_cap_difference']:.1f} cycles."
        )
    return "\n".join(lines) + "\n"
