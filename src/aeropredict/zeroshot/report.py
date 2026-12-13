"""Analyses of the zero-shot runs from saved predictions and the health index (ADR 013)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from aeropredict.config import DataConfig, TrainingConfig
from aeropredict.data.ingestion import load_observations, raw_paths
from aeropredict.data.preprocessing import add_training_rul
from aeropredict.evaluation.cross_validation import protocol_folds
from aeropredict.zeroshot.evaluation import SHORT_CONTEXT, ZS2_PREFIX, ZS_PREFIX
from aeropredict.zeroshot.health_index import (
    THRESHOLD_QUANTILE_V1,
    THRESHOLD_QUANTILE_V2,
    HealthIndex,
    hi_quality,
)

BANDS = (0, 30, 80, 150, 201)
LABELS = ("0-30", "30-80", "80-150", "150+")
TARGET = 0.8


def _rmse(error: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(error)))) if len(error) else float("nan")


def load_predictions(data: DataConfig, prefix: str = ZS_PREFIX) -> pd.DataFrame:
    """Return the saved zero-shot rows of ``cv_predictions`` with ``prefix`` (CSV or Parquet)."""
    stem = data.metrics_dir() / "cv_predictions"
    path = next(p for p in (stem.with_suffix(".csv"), stem.with_suffix(".parquet")) if p.is_file())
    table = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
    return table.loc[table["model"].str.startswith(prefix)].copy()


def error_table(predictions: pd.DataFrame, max_rul: int) -> pd.DataFrame:
    """RMSE and bias per model: overall (true RUL ≤ ``max_rul``), by band, and by context length."""
    rows = []
    for model, group in predictions.groupby("model"):
        error = group["predicted_rul"] - group["true_rul"]
        main = group["true_rul"] <= max_rul
        row = {"model": model, "rmse_main": _rmse(error[main]), "bias_main": error[main].mean()}
        band = pd.cut(group["true_rul"], BANDS, right=False, labels=LABELS)
        for label in LABELS:
            mask = band == label
            row[f"rmse_{label}"] = _rmse(error[mask])
            row[f"bias_{label}"] = float(error[mask].mean())
        short = main & (group["context_length"] < SHORT_CONTEXT)
        row["n_short_context"] = int(short.sum())
        row["rmse_short_context"] = _rmse(error[short])
        row["rmse_long_context"] = _rmse(error[main & ~short])
        row["share_at_200"] = float((group.loc[main, "predicted_rul"] >= 200).mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("rmse_main", ignore_index=True)


def interval_table(predictions: pd.DataFrame, max_rul: int) -> pd.DataFrame:
    """Coverage and width of the approximate 80% RUL band (true RUL ≤ ``max_rul``)."""
    rows = []
    for model, group in predictions.groupby("model"):
        group = group.loc[group["rul_lo"].notna() & (group["true_rul"] <= max_rul)]
        if group.empty:
            continue
        inside = (group["true_rul"] >= group["rul_lo"]) & (group["true_rul"] <= group["rul_hi"])
        row = {
            "model": model,
            "coverage": float(inside.mean()),
            "width": float((group["rul_hi"] - group["rul_lo"]).mean()),
            "below_lower": float((group["true_rul"] < group["rul_lo"]).mean()),
        }
        band = pd.cut(group["true_rul"], BANDS, right=False, labels=LABELS)
        for label in LABELS[:3]:
            row[f"coverage_{label}"] = float(inside[band == label].mean())
            row[f"width_{label}"] = float((group["rul_hi"] - group["rul_lo"])[band == label].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def hi_quality_table(
    data: DataConfig, config: TrainingConfig, quantile: float = THRESHOLD_QUANTILE_V1
) -> pd.DataFrame:
    """Threshold-crossing quality of the HI itself, without any forecast, in every fold."""
    raw = load_observations(raw_paths(data.raw_dir, data.subset)[0])
    train = add_training_rul(raw, config.rul_cap)
    rows = []
    for fold in protocol_folds(train, config):
        index = HealthIndex(quantile).fit(fold.fitting, config)
        for part, frame in (("fitting", fold.fitting), ("validation", fold.validation)):
            quality = hi_quality(index.transform(frame), index.threshold_)
            rows.append(quality.assign(part=part, repeat=fold.repeat, fold=fold.fold).reset_index())
    return pd.concat(rows, ignore_index=True)


def summarize_hi(quality: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Share of engines whose HI crosses before failure, and the crossing-minus-failure gap."""
    out = {}
    for part, group in quality.groupby("part"):
        crossed = group.loc[group["crossed"], "gap"]
        out[part] = {
            "engines": int(len(group)),
            "crossed_share": float(group["crossed"].mean()),
            "gap_mean": float(crossed.mean()),
            "gap_median": float(crossed.median()),
            "gap_p10": float(crossed.quantile(0.1)),
            "gap_p90": float(crossed.quantile(0.9)),
            "abs_gap_mean": float(crossed.abs().mean()),
        }
    return out


def oracle_table(
    data: DataConfig, config: TrainingConfig, quantile: float = THRESHOLD_QUANTILE_V1
) -> dict[str, float]:
    """Diagnostic ceiling: RUL read from the engine's own true future HI (not a candidate).

    For every scored cutoff the observed smoothed HI after the cutoff stands in for a perfect
    forecast; the first step at or below the threshold is the RUL, 200 if the observed HI never
    gets there before failure. It shows how much error comes from the HI and threshold alone.
    """
    raw = load_observations(raw_paths(data.raw_dir, data.subset)[0])
    train = add_training_rul(raw, config.rul_cap)
    errors, never = [], []
    for fold in protocol_folds(train, config):
        index = HealthIndex(quantile).fit(fold.fitting, config)
        series = index.transform(fold.validation)
        by_unit = {int(u): g for u, g in series.groupby("unit_id")}
        for unit, cycle, true in zip(
            fold.endpoints["unit_id"], fold.endpoints["cycle"], fold.endpoints["rul"], strict=True
        ):
            future = by_unit[int(unit)]["hi"].to_numpy()[int(cycle) :]
            crossed = np.flatnonzero(future <= index.threshold_)
            estimate = crossed[0] + 1 if crossed.size else 200
            if true <= config.protocol.selection_max_rul:
                errors.append(estimate - true)
                never.append(not crossed.size)
    errors = np.asarray(errors, dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "bias": float(errors.mean()),
        "share_never_crossing": float(np.mean(never)),
        "cutoffs": len(errors),
    }


def conformal_reference(data: DataConfig) -> dict[str, float] | None:
    """GRU M1 symmetric 80% cross-conformal result (ADR 011) on true RUL <= 150, if saved."""
    saved = data.metrics_dir() / "conformal_cv.json"
    if not saved.is_file():
        return None
    for row in json.loads(saved.read_text(encoding="utf-8"))["results"]["gru"]:
        if row["method"] == "m1_symmetric" and row["level"] == TARGET and row["band"] == "le150":
            return {key: row[key] for key in ("coverage", "width", "danger")}
    return None


def write_report(data: DataConfig, config: TrainingConfig, version: int = 1) -> Path:
    """Write the error, interval, and HI-quality tables (``version`` 2 is ADR 014's threshold)."""
    v2 = version == 2
    prefix, quantile = (
        (ZS2_PREFIX, THRESHOLD_QUANTILE_V2) if v2 else (ZS_PREFIX, THRESHOLD_QUANTILE_V1)
    )
    max_rul = config.protocol.selection_max_rul
    predictions = load_predictions(data, prefix)
    quality = hi_quality_table(data, config, quantile)
    report = {
        "errors": error_table(predictions, max_rul).round(3).to_dict(orient="records"),
        "intervals": interval_table(predictions, max_rul).round(4).to_dict(orient="records"),
        "hi_quality": summarize_hi(quality),
        "threshold_quantile": quantile,
        "oracle_true_future_hi_v2" if v2 else "oracle_true_future_hi": oracle_table(
            data, config, quantile
        ),
        "conformal_reference": conformal_reference(data),
        "max_rul": max_rul,
    }
    path = data.metrics_dir() / ("zeroshot_report_v2.json" if v2 else "zeroshot_report.json")
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
