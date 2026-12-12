"""Compare raw and operating-condition-normalized candidates on saved CV predictions (ADR 015)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from aeropredict.config import DataConfig, ProtocolConfig
from aeropredict.data.ingestion import SETTINGS, load_observations, raw_paths
from aeropredict.evaluation.benchmark import (
    BAND_EDGES,
    _interval,
    _metrics_from_totals,
    bootstrap_totals,
    engine_stats,
    load_predictions,
    resample_counts,
    restrict_to_common_folds,
    select_main,
)
from aeropredict.features.operating_conditions import N_CONDITIONS, RANDOM_STATE, SUFFIX


def split_variants(predictions: pd.DataFrame) -> pd.DataFrame:
    """Add ``base_mode`` and ``variant`` (raw or normalized) columns from the feature mode."""
    mode = predictions["feature_mode"]
    normalized = mode.str.endswith(SUFFIX)
    return predictions.assign(
        base_mode=mode.str.removesuffix(SUFFIX),
        variant=np.where(normalized, "normalized", "raw"),
    )


def _band(true_rul: pd.Series, limit: int) -> pd.Series:
    labels = [f"0-{BAND_EDGES[0]}", f"{BAND_EDGES[0]}-{BAND_EDGES[1]}", f"{BAND_EDGES[1]}-{limit}"]
    edges = [-np.inf, *BAND_EDGES, limit + 1e-9]
    return pd.cut(true_rul, edges, labels=labels, right=False).astype(str)


def paired_comparison(
    predictions: pd.DataFrame, protocol: ProtocolConfig, seed: int
) -> list[dict[str, object]]:
    """Raw versus normalized for every model, mode, and target present in both variants.

    Both variants score identical cutoffs, so engines align. The interval is a paired
    engine-level bootstrap of ``RMSE(normalized) - RMSE(raw)`` (negative: normalization helps).
    """
    limit = protocol.selection_max_rul
    table = split_variants(predictions)
    rows = []
    keys = table.loc[table["variant"].eq("normalized"), ["model", "base_mode", "target"]]
    for model, base_mode, target in keys.drop_duplicates().itertuples(index=False):
        pair = table.loc[
            table["model"].eq(model) & table["base_mode"].eq(base_mode) & table["target"].eq(target)
        ]
        if pair["variant"].nunique() < 2:
            continue
        pair, folds, _ = restrict_to_common_folds(pair)
        main = select_main(pair, limit)
        candidates, stats = engine_stats(main)
        index = {v: i for i, v in enumerate(candidates["feature_mode"])}
        raw_i = index[base_mode]
        norm_i = index[base_mode + SUFFIX]
        counts = resample_counts(stats.shape[1], protocol.bootstrap_resamples, seed)
        boot = _metrics_from_totals(bootstrap_totals(stats, counts))["rmse"]
        pooled = _metrics_from_totals(stats.sum(axis=1))["rmse"]
        low, high = _interval(boot[norm_i] - boot[raw_i])
        row: dict[str, object] = {
            "model": model,
            "feature_mode": base_mode,
            "target": target,
            "folds": folds,
            "rmse_raw": float(pooled[raw_i]),
            "rmse_normalized": float(pooled[norm_i]),
            "diff": float(pooled[norm_i] - pooled[raw_i]),
            "diff_ci_low": float(low),
            "diff_ci_high": float(high),
        }
        band = main.assign(
            error=main["predicted_rul"] - main["true_rul"],
            band=_band(main["true_rul"], limit),
        )
        for name, mode in (("raw", base_mode), ("normalized", base_mode + SUFFIX)):
            for label, part in band.loc[band["feature_mode"].eq(mode)].groupby("band"):
                row[f"{name}_{label}_rmse"] = float(np.sqrt((part["error"] ** 2).mean()))
                row[f"{name}_{label}_bias"] = float(part["error"].mean())
        rows.append(row)
    return rows


def condition_check(data: DataConfig) -> dict[str, object]:
    """Document how the six KMeans clusters line up with the rounded setting combinations.

    Uses the setting columns of the whole training file (no labels, no test): a diagnostic of
    the cluster assignment, not a model-selection step.
    """
    raw = load_observations(raw_paths(data.raw_dir, data.subset)[0])
    settings = raw[list(SETTINGS)]
    labels = KMeans(N_CONDITIONS, random_state=RANDOM_STATE, n_init=10).fit(settings).labels_
    combo = (
        settings["setting_1"].round(0).astype(str)
        + "/"
        + settings["setting_2"].round(2).astype(str)
    )
    return {
        "rounded_setting_combinations": int(combo.nunique()),
        "combinations_per_cluster": pd.crosstab(labels, combo).gt(0).sum(axis=1).tolist(),
        "cluster_sizes": np.bincount(labels).tolist(),
    }


def reference_rmse(
    directory: Path, protocol: ProtocolConfig, families: list[tuple[str, str, str]]
) -> dict[str, float]:
    """Pooled main RMSE on the common folds of another subset's saved predictions (FD001)."""
    predictions = load_predictions(directory)
    out = {}
    for model, mode, target in families:
        part = predictions.loc[
            predictions["model"].eq(model)
            & predictions["feature_mode"].eq(mode)
            & predictions["target"].eq(target)
        ]
        if part.empty:
            continue
        main = select_main(part, protocol.selection_max_rul)
        out[f"{model}|{mode}|{target}"] = float(
            np.sqrt(((main["predicted_rul"] - main["true_rul"]) ** 2).mean())
        )
    return out


def write_report(data: DataConfig, protocol: ProtocolConfig, seed: int) -> Path:
    """Write ``opnorm_report.json`` next to the subset's benchmark card."""
    predictions = load_predictions(data.metrics_dir())
    pairs = paired_comparison(predictions, protocol, seed)
    families = [(p["model"], p["feature_mode"], p["target"]) for p in pairs]
    gru = predictions.loc[
        predictions["model"].eq("gru") & predictions["feature_mode"].eq("window" + SUFFIX)
    ]
    if not gru.empty:
        families.append(("gru", "window", "piecewise"))
    fd001 = data.metrics_dir().parent / "FD001"
    report = {
        "subset": data.subset,
        "conditions": condition_check(data),
        "pairs": pairs,
        "fd001_reference_rmse": reference_rmse(fd001, protocol, families) if fd001.is_dir() else {},
        "max_rul": protocol.selection_max_rul,
    }
    path = data.metrics_dir() / "opnorm_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
