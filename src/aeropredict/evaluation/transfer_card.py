"""Compare transfer and in-domain errors on identical cutoffs and write the transfer card."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from aeropredict.config import ProtocolConfig
from aeropredict.evaluation.benchmark import CI_LEVEL, load_predictions, resample_counts
from aeropredict.evaluation.conformal import (
    interval_metrics,
    load_calibration,
    predict_bounds,
)
from aeropredict.evaluation.transfer import FAMILIES

CUTOFF_KEY = ["repeat", "unit_id", "cutoff_cycle", "true_rul"]
BANDS = {"0-30": (0, 30), "30-80": (30, 80), "80-150": (80, 150 + 1e-9), "150+": (150 + 1e-9, 1e9)}


def family_rows(predictions: pd.DataFrame, family: str) -> pd.DataFrame:
    """Rows of one family's best variant."""
    model, mode, target = FAMILIES.get(family, (family, "temporal", "piecewise"))
    mask = (
        (predictions["model"] == model)
        & (predictions["feature_mode"] == mode)
        & (predictions["target"] == target)
    )
    return predictions[mask]


def aligned_pair(
    transfer: pd.DataFrame, in_domain: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restrict both tables to common folds, check identical cutoffs, and order them alike."""
    fold = ["repeat", "fold"]
    common = set(map(tuple, transfer[fold].drop_duplicates().to_numpy())) & set(
        map(tuple, in_domain[fold].drop_duplicates().to_numpy())
    )
    if not common:
        raise ValueError("Transfer and in-domain predictions share no fold")

    def keep(frame: pd.DataFrame) -> pd.DataFrame:
        mask = [tuple(row) in common for row in frame[fold].to_numpy()]
        return frame[mask].sort_values(CUTOFF_KEY, ignore_index=True)

    transfer, in_domain = keep(transfer), keep(in_domain)
    if len(transfer) != len(in_domain) or not transfer[CUTOFF_KEY].equals(in_domain[CUTOFF_KEY]):
        raise ValueError("Transfer and in-domain evaluation use different cutoffs")
    return transfer, in_domain


def rmse(error: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean(np.square(error)))) if len(error) else float("nan")


def paired_penalty(
    transfer: pd.DataFrame, in_domain: pd.DataFrame, resamples: int, seed: int
) -> dict[str, float]:
    """Pooled RMSE difference (transfer - in-domain) with an engine-level paired bootstrap.

    Whole engines (all their cutoffs in every repeat) are resampled together, and both
    models are scored on the same resampled engines.
    """
    engines = np.sort(transfer["unit_id"].unique())
    index = {unit: i for i, unit in enumerate(engines)}
    position = transfer["unit_id"].map(index).to_numpy()
    sq = np.zeros((2, len(engines)))
    np.add.at(sq[0], position, (transfer["predicted_rul"] - transfer["true_rul"]).to_numpy() ** 2)
    np.add.at(sq[1], position, (in_domain["predicted_rul"] - in_domain["true_rul"]).to_numpy() ** 2)
    count = np.bincount(position, minlength=len(engines)).astype(float)
    counts = resample_counts(len(engines), resamples, seed).astype(float)
    n = counts @ count
    boot = np.sqrt((counts @ sq[0]) / n) - np.sqrt((counts @ sq[1]) / n)
    tail = 100 * (1 - CI_LEVEL) / 2
    point = np.sqrt(sq[0].sum() / count.sum()) - np.sqrt(sq[1].sum() / count.sum())
    return {
        "transfer_rmse": float(np.sqrt(sq[0].sum() / count.sum())),
        "in_domain_rmse": float(np.sqrt(sq[1].sum() / count.sum())),
        "penalty": float(point),
        "penalty_ci_low": float(np.percentile(boot, tail)),
        "penalty_ci_high": float(np.percentile(boot, 100 - tail)),
        "cutoffs": int(count.sum()),
        "engines": len(engines),
    }


def fold_rmse(frame: pd.DataFrame) -> pd.Series:
    """RMSE per (repeat, fold)."""
    squared = (frame["predicted_rul"] - frame["true_rul"]) ** 2
    return squared.groupby([frame["repeat"], frame["fold"]]).mean().pow(0.5)


def band_table(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """RMSE and signed bias (prediction - truth; positive = predicted too late) per RUL band."""
    error = frame["predicted_rul"] - frame["true_rul"]
    table = {}
    for name, (low, high) in BANDS.items():
        inside = (frame["true_rul"] >= low) & (frame["true_rul"] < high)
        table[name] = {
            "n": int(inside.sum()),
            "rmse": rmse(error[inside].to_numpy()),
            "bias": float(error[inside].mean()) if inside.any() else float("nan"),
        }
    return table


def cluster_comparison(
    transfer: pd.DataFrame,
    in_domain: pd.DataFrame,
    clusters: pd.DataFrame,
    resamples: int,
    seed: int,
) -> dict[str, dict]:
    """Penalty and bias per inferred cluster, on cutoffs with the given rows."""
    result = {}
    for name in sorted(clusters["cluster"].unique()):
        units = clusters.loc[clusters["cluster"] == name, "unit_id"]
        keep = transfer["unit_id"].isin(units).to_numpy()
        t, i = transfer[keep], in_domain[keep]
        result[name] = {
            "engines": int(units.nunique()),
            "cutoffs": int(keep.sum()),
            **paired_penalty(t, i, resamples, seed),
            "transfer_bias": float((t["predicted_rul"] - t["true_rul"]).mean()),
            "in_domain_bias": float((i["predicted_rul"] - i["true_rul"]).mean()),
        }
    return result


def conformal_shift(
    transfer: pd.DataFrame, calibration_path: Path, levels: tuple[float, ...] = (0.8, 0.9)
) -> dict:
    """Apply FD001-calibrated intervals to transfer predictions without recalibrating."""
    calibration, method = load_calibration(calibration_path)
    result: dict = {"method": method, "levels": {}}
    for level in levels:
        lower, upper = predict_bounds(
            calibration, method, level, transfer["predicted_rul"].to_numpy()
        )
        frame = transfer.assign(lower=lower, upper=upper)
        folds = [
            interval_metrics(g["true_rul"], g["lower"], g["upper"])
            for _, g in frame.groupby(["repeat", "fold"])
        ]
        pooled = interval_metrics(frame["true_rul"], lower, upper)
        summary = {}
        for band in pooled:
            cells = {
                key: np.array([f[band][key] for f in folds], dtype=float)
                for key in ("coverage", "width", "danger")
            }
            summary[band] = {
                "n": pooled[band]["n"],
                **{f"{k}_mean": float(np.nanmean(v)) for k, v in cells.items()},
                **{f"{k}_std": float(np.nanstd(v, ddof=1)) for k, v in cells.items()},
                "coverage_pooled": pooled[band]["coverage"],
                "danger_pooled": pooled[band]["danger"],
            }
        result["levels"][f"{round(level * 100)}"] = summary
    return result


def build_transfer_card(
    transfer: pd.DataFrame,
    in_domain: pd.DataFrame,
    families: list[str],
    protocol: ProtocolConfig,
    seed: int,
    source: str,
    target: str,
    clusters: tuple[pd.DataFrame, dict] | None = None,
    calibration_path: Path | None = None,
    source_conformal: dict | None = None,
) -> dict:
    """Assemble the transfer card: per-family penalty, bands, clusters, and conformal shift."""
    limit = protocol.selection_max_rul
    card: dict = {
        "source": source,
        "target": target,
        "selection_max_rul": limit,
        "bootstrap_resamples": protocol.bootstrap_resamples,
        "families": {},
    }
    pairs = {}
    for family in families:
        t, i = aligned_pair(family_rows(transfer, family), family_rows(in_domain, family))
        pairs[family] = (t, i)
        main = t["true_rul"] <= limit
        t_main, i_main = t[main], i[main]
        t_fold, i_fold = fold_rmse(t_main), fold_rmse(i_main)
        diff_fold = t_fold - i_fold
        card["families"][family] = {
            "folds": int(len(t_fold)),
            **paired_penalty(t_main, i_main, protocol.bootstrap_resamples, seed),
            "transfer_fold_rmse_mean": float(t_fold.mean()),
            "transfer_fold_rmse_std": float(t_fold.std()),
            "in_domain_fold_rmse_mean": float(i_fold.mean()),
            "in_domain_fold_rmse_std": float(i_fold.std()),
            "penalty_fold_mean": float(diff_fold.mean()),
            "penalty_fold_std": float(diff_fold.std()),
            "transfer_bands": band_table(t),
            "in_domain_bands": band_table(i),
        }
    if clusters is not None:
        table, description = clusters
        card["clusters"] = {"description": description, "families": {}}
        for family, (t, i) in pairs.items():
            main = (t["true_rul"] <= limit).to_numpy()
            card["clusters"]["families"][family] = cluster_comparison(
                t[main].reset_index(drop=True),
                i[main].reset_index(drop=True),
                table,
                protocol.bootstrap_resamples,
                seed,
            )
    if calibration_path is not None and "gru" in pairs:
        gru = pairs["gru"][0]
        card["conformal_shift"] = {
            **conformal_shift(
                gru[gru["true_rul"] <= limit].reset_index(drop=True), calibration_path
            ),
            "source_cv_reference": source_conformal,
            "population": f"GRU transfer predictions, true RUL <= {limit}",
        }
        card["conformal_shift"]["all_bands"] = conformal_shift(gru, calibration_path)["levels"]
    return card


def _fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def render_markdown(card: dict) -> str:
    """Render the card as Markdown."""
    lines = [
        f"# Transfer card · {card['source']} to {card['target']}",
        "",
        f"Models fitted on {card['source']} (sensor selection and scaling unchanged) and scored on "
        f"the {card['target']} training engines at the protocol cutoffs. In-domain is "
        f"cross-validation on {card['target']}. Main metric: RMSE at true RUL ≤ "
        f"{card['selection_max_rul']}, pooled over the 15 folds. Penalty = transfer − in-domain, "
        f"95% paired engine bootstrap ({card['bootstrap_resamples']} resamples).",
        "",
        "| Family | In-domain RMSE (fold mean ± std) | Transfer RMSE (fold mean ± std) | "
        "Pooled penalty [95% CI] | Fold penalty (mean ± std) |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for family, row in card["families"].items():
        lines.append(
            f"| {family} | {_fmt(row['in_domain_fold_rmse_mean'])} ± "
            f"{_fmt(row['in_domain_fold_rmse_std'])} | {_fmt(row['transfer_fold_rmse_mean'])} ± "
            f"{_fmt(row['transfer_fold_rmse_std'])} | {row['penalty']:+.2f} "
            f"[{row['penalty_ci_low']:+.2f}, {row['penalty_ci_high']:+.2f}] | "
            f"{row['penalty_fold_mean']:+.2f} ± {row['penalty_fold_std']:.2f} |"
        )
    lines += [
        "",
        "## Error by true-RUL band (RMSE / bias; bias > 0 means predicted too late)",
        "",
        "| Family | Domain | 0-30 | 30-80 | 80-150 | 150+ |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for family, row in card["families"].items():
        for domain, key in (("in-domain", "in_domain_bands"), ("transfer", "transfer_bands")):
            cells = [
                f"{_fmt(b['rmse'], 1)} / {b['bias']:+.1f}" if b["n"] else "n/a"
                for b in row[key].values()
            ]
            lines.append(f"| {family} | {domain} | " + " | ".join(cells) + " |")
    if "clusters" in card:
        d = card["clusters"]["description"]
        lines += [
            "",
            "## Inferred clusters (exploratory; not fault types)",
            "",
            f"Two clusters by KMeans on standardised sensor slopes over the last {d['window']} "
            f"cycles. Sizes {d['sizes']}, mean lifetime {d['mean_lifetime']}, silhouette "
            f"{d['silhouette']:.2f}. Most separating sensors (standardised slope gap): "
            f"{d['most_separating_sensors']}.",
            "",
            "| Family | Cluster | Engines | In-domain RMSE | Transfer RMSE | Penalty [95% CI] | "
            "Transfer bias |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: |",
        ]
        for family, clusters in card["clusters"]["families"].items():
            for name, row in clusters.items():
                lines.append(
                    f"| {family} | {name} | {row['engines']} | {_fmt(row['in_domain_rmse'])} | "
                    f"{_fmt(row['transfer_rmse'])} | {row['penalty']:+.2f} "
                    f"[{row['penalty_ci_low']:+.2f}, {row['penalty_ci_high']:+.2f}] | "
                    f"{row['transfer_bias']:+.1f} |"
                )
    if "conformal_shift" in card:
        shift = card["conformal_shift"]
        lines += [
            "",
            f"## Conformal shift ({shift['method']} calibrated on {card['source']}, not recalibrated)",
            "",
            f"{shift['population']}. Mean ± std over folds.",
            "",
            "| Level | Coverage | Width | Dangerous side | Coverage 0-30 | 30-80 | 80-150 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for level, bands in shift["levels"].items():
            main = bands["le150"]
            lines.append(
                f"| {level}% | {main['coverage_mean'] * 100:.1f} ± {main['coverage_std'] * 100:.1f}% | "
                f"{main['width_mean']:.1f} | {main['danger_mean'] * 100:.1f} ± "
                f"{main['danger_std'] * 100:.1f}% | "
                + " | ".join(
                    f"{bands[b]['coverage_mean'] * 100:.1f}%" for b in ("0-30", "30-80", "80-150")
                )
                + " |"
            )
    return "\n".join(lines) + "\n"


def make_transfer_card(
    directory: Path,
    in_domain_directory: Path,
    families: list[str],
    protocol: ProtocolConfig,
    seed: int,
    source: str,
    target: str,
    clusters: tuple[pd.DataFrame, dict] | None = None,
    calibration_path: Path | None = None,
    source_conformal: dict | None = None,
) -> tuple[Path, Path]:
    """Write ``transfer_card.json`` and ``.md`` from the saved transfer and in-domain tables."""
    transfer = pd.read_csv(directory / "transfer_predictions.csv")
    card = build_transfer_card(
        transfer,
        load_predictions(in_domain_directory),
        families,
        protocol,
        seed,
        source,
        target,
        clusters,
        calibration_path,
        source_conformal,
    )
    json_path, md_path = directory / "transfer_card.json", directory / "transfer_card.md"
    json_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(card), encoding="utf-8")
    return json_path, md_path
