"""Build a benchmark card from cross-validation predictions.

The card reports how stable each candidate is, not just its mean. Ranking and selection use
only cutoffs with true RUL at or below ``selection_max_rul``. Uncertainty comes from an
engine-level bootstrap, because cutoffs of one engine are strongly correlated.
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from aeropredict.config import ProtocolConfig
from aeropredict.evaluation.metrics import phm_penalties

CANDIDATE = ["model", "feature_mode", "target"]
FOLD = ["repeat", "fold"]
CI_LEVEL = 0.95
# Band edges on true RUL: [0, 30), [30, 80), [80, selection_max_rul], (selection_max_rul, inf).
BAND_EDGES = (30, 80)


def band_labels(selection_max_rul: int) -> list[str]:
    """Name the four RUL bands; the last one lies above the selection threshold."""
    low, mid = BAND_EDGES
    return [f"0-{low}", f"{low}-{mid}", f"{mid}-{selection_max_rul}", f"{selection_max_rul}+"]


def assign_band(true_rul: pd.Series | np.ndarray, selection_max_rul: int) -> np.ndarray:
    """Map true RUL to a band label. Lower edges are inclusive and the selection edge too.

    So 30 falls in 30-80, 80 in 80-150, 150 in 80-150, and 151 in 150+.
    """
    values = np.asarray(true_rul, dtype=float)
    index = np.searchsorted([*BAND_EDGES, np.nextafter(selection_max_rul, np.inf)], values, "right")
    return np.asarray(band_labels(selection_max_rul))[index]


def restrict_to_common_folds(predictions: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Keep only the (repeat, fold) pairs scored for every candidate.

    A candidate run in ``--quick`` mode covers fewer folds than the others, and comparing
    means over different folds would be unfair. Cutoffs depend only on (seed, repeat,
    engine), so candidates share them within a common fold. Returns the restricted table,
    the number of folds kept, and the number of distinct folds in the input.
    """
    fold_id = predictions["repeat"] * 100_000 + predictions["fold"]
    per_candidate = fold_id.groupby([predictions[c] for c in CANDIDATE]).agg(set)
    common = set.intersection(*per_candidate)
    if not common:
        raise ValueError("Candidates share no common folds")
    return predictions.loc[fold_id.isin(common)], len(common), fold_id.nunique()


def select_main(predictions: pd.DataFrame, selection_max_rul: int) -> pd.DataFrame:
    """Keep only cutoffs that count towards ranking and selection (true RUL <= threshold)."""
    return predictions.loc[predictions["true_rul"] <= selection_max_rul]


def _with_errors(predictions: pd.DataFrame) -> pd.DataFrame:
    error = predictions["predicted_rul"] - predictions["true_rul"]
    return predictions.assign(
        error=error,
        squared=error**2,
        absolute=error.abs(),
        phm=phm_penalties(predictions["true_rul"], predictions["predicted_rul"]),
    )


def fold_metrics(main: pd.DataFrame) -> pd.DataFrame:
    """RMSE, MAE, and mean PHM penalty per candidate and fold on the selection population."""
    scored = _with_errors(main)
    table = scored.groupby([*CANDIDATE, *FOLD]).agg(
        mse=("squared", "mean"), mae=("absolute", "mean"), phm=("phm", "mean")
    )
    table["rmse"] = np.sqrt(table.pop("mse"))
    return table.reset_index()


def resample_counts(n_engines: int, n_resamples: int, seed: int) -> np.ndarray:
    """Draw engines with replacement; row ``b`` holds how often each engine enters resample ``b``."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_engines, size=(n_resamples, n_engines))
    return np.stack([np.bincount(row, minlength=n_engines) for row in draws])


def engine_stats(main: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Sufficient statistics per candidate and engine: n, squared, absolute error, PHM sum.

    Returns the candidate table and an array of shape (candidates, engines, 4). Every
    candidate scores the same cutoffs, so engines align across candidates.
    """
    scored = _with_errors(main).assign(n=1)
    engines = np.sort(scored["unit_id"].unique())
    grouped = scored.groupby([*CANDIDATE, "unit_id"])[["n", "squared", "absolute", "phm"]].sum()
    candidates = grouped.index.droplevel("unit_id").unique().to_frame(index=False)
    stats = np.stack(
        [
            grouped.xs(tuple(row), level=CANDIDATE).reindex(engines, fill_value=0.0).to_numpy()
            for row in candidates.itertuples(index=False)
        ]
    )
    return candidates, stats


def bootstrap_totals(stats: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Sum engine statistics over bootstrap resamples: (candidates, resamples, 4).

    Whole engines (all their cutoffs in every repeat) enter or leave a resample together.
    """
    return np.einsum("be,ces->cbs", counts.astype(float), stats)


def _metrics_from_totals(totals: np.ndarray) -> dict[str, np.ndarray]:
    n = totals[..., 0]
    return {
        "rmse": np.sqrt(totals[..., 1] / n),
        "mae": totals[..., 2] / n,
        "phm": totals[..., 3] / n,
    }


def _interval(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tail = 100 * (1 - CI_LEVEL) / 2
    return np.percentile(values, tail, axis=-1), np.percentile(values, 100 - tail, axis=-1)


def ranking_stability(folds: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Count first places, average ranks, and compare orderings between folds.

    Each repeat x fold ranks the candidates by main-metric RMSE. Exactly one candidate is
    first per fold, so the first-place counts sum to the number of folds. The summary gives
    the mean Kendall tau between every pair of fold rankings.
    """
    wide = folds.pivot_table(index=FOLD, columns=CANDIDATE, values="rmse")
    ranks = wide.rank(axis=1, method="average")
    first = pd.Series(wide.to_numpy().argmin(axis=1)).map(dict(enumerate(wide.columns)))
    wins = first.value_counts().reindex(wide.columns, fill_value=0)
    table = pd.DataFrame(
        {"first_places": wins.to_numpy(), "mean_rank": ranks.mean().to_numpy()},
        index=wide.columns,
    )
    table.index.names = CANDIDATE
    taus = [
        kendalltau(ranks.iloc[i], ranks.iloc[j]).statistic
        for i, j in combinations(range(len(ranks)), 2)
    ]
    summary = {
        "n_folds": len(wide),
        "n_pairs": len(taus),
        "kendall_tau_mean": float(np.nanmean(taus)) if taus else float("nan"),
    }
    return table.reset_index(), summary


def band_errors(predictions: pd.DataFrame, selection_max_rul: int) -> pd.DataFrame:
    """Pooled RMSE, mean signed error (predicted - true), and sample count per RUL band.

    Negative bias means the model predicts failure earlier than it happens.
    """
    labelled = predictions.assign(rul_band=assign_band(predictions["true_rul"], selection_max_rul))
    labelled = labelled.assign(error=labelled["predicted_rul"] - labelled["true_rul"])
    table = (
        labelled.assign(squared=labelled["error"] ** 2)
        .groupby([*CANDIDATE, "rul_band"])
        .agg(n=("error", "size"), mse=("squared", "mean"), bias=("error", "mean"))
        .reset_index()
    )
    table["rmse"] = np.sqrt(table.pop("mse"))
    order = {label: i for i, label in enumerate(band_labels(selection_max_rul))}
    table["band_order"] = table["rul_band"].map(order)
    return table.sort_values([*CANDIDATE, "band_order"], ignore_index=True).drop(
        columns="band_order"
    )


def build_benchmark_card(predictions: pd.DataFrame, protocol: ProtocolConfig, seed: int) -> dict:
    """Compute ranking, uncertainty, RUL-band errors, stability, and paired comparisons."""
    limit = protocol.selection_max_rul
    predictions, folds_used, folds_available = restrict_to_common_folds(predictions)
    main = select_main(predictions, limit)
    if main.empty:
        raise ValueError(f"No cutoffs with true RUL <= {limit}")
    folds = fold_metrics(main)
    summary = folds.groupby(CANDIDATE).agg(
        **{
            f"{metric}_{stat}": (metric, fn)
            for metric in ("rmse", "mae", "phm")
            for stat, fn in (("mean", "mean"), ("std", "std"))
        }
    )
    all_folds = fold_metrics(predictions).groupby(CANDIDATE)["rmse"].mean()
    summary["rmse_all_ruls"] = all_folds.reindex(summary.index)
    summary = summary.reset_index()

    candidates, stats = engine_stats(main)
    counts = resample_counts(stats.shape[1], protocol.bootstrap_resamples, seed)
    boot = _metrics_from_totals(bootstrap_totals(stats, counts))
    bootstrap = candidates.copy()
    for metric in ("rmse", "mae", "phm"):
        bootstrap[f"{metric}_ci_low"], bootstrap[f"{metric}_ci_high"] = _interval(boot[metric])
    bootstrap["rmse_pooled"] = _metrics_from_totals(stats.sum(axis=1))["rmse"]

    ranking = summary.merge(bootstrap, on=CANDIDATE).sort_values("rmse_mean", ignore_index=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    ranking["rank_all_ruls"] = ranking["rmse_all_ruls"].rank(method="min").astype(int)
    stability, tau = ranking_stability(folds)
    ranking = ranking.merge(stability, on=CANDIDATE)

    position = {tuple(row): i for i, row in enumerate(candidates.itertuples(index=False))}
    best = tuple(ranking.loc[0, CANDIDATE])
    rows = [position[tuple(row)] for row in ranking[CANDIDATE].itertuples(index=False)]
    difference = boot["rmse"][rows] - boot["rmse"][position[best]]
    low, high = _interval(difference)
    ranking["rmse_diff_vs_best"] = ranking["rmse_pooled"] - ranking.loc[0, "rmse_pooled"]
    ranking["diff_ci_low"], ranking["diff_ci_high"] = low, high
    ranking["indistinguishable_from_best"] = (low <= 0) & (high >= 0) & (ranking["rank"] > 1)

    bands = band_errors(predictions, limit)
    return {
        "protocol": {
            "selection_max_rul": limit,
            "cutoff_rul_range": list(protocol.cutoff_rul_range),
            "n_repeats": int(predictions["repeat"].nunique()),
            "n_folds_per_repeat": int(predictions.groupby("repeat")["fold"].nunique().max()),
            "folds_used": folds_used,
            "folds_available": folds_available,
            "bootstrap_resamples": protocol.bootstrap_resamples,
            "ci_level": CI_LEVEL,
            "seed": seed,
            "n_engines": int(predictions["unit_id"].nunique()),
            "n_main_cutoffs": int(
                main.drop_duplicates(["unit_id", "repeat", "cutoff_cycle"]).shape[0]
            ),
            "n_cutoffs_above_threshold": int(
                predictions.loc[predictions["true_rul"] > limit]
                .drop_duplicates(["unit_id", "repeat", "cutoff_cycle"])
                .shape[0]
            ),
            "phm_unit": "mean penalty per cutoff",
        },
        "best": dict(zip(CANDIDATE, best, strict=True)),
        "ranking": ranking.to_dict("records"),
        "bands": bands.to_dict("records"),
        "stability": tau,
    }


def _name(row: dict) -> str:
    return f"{row['model']} · {row['feature_mode']} · {row['target']}"


def render_markdown(card: dict) -> str:
    """Render the card as readable Markdown tables."""
    p = card["protocol"]
    limit = p["selection_max_rul"]
    ci = f"{p['ci_level']:.0%}"
    lines = [
        "# Benchmark card",
        "",
        f"Main metric: RMSE on cutoffs with true RUL ≤ {limit} "
        f"({p['n_main_cutoffs']} cutoffs over {p['n_engines']} engines, "
        f"{p['n_folds_per_repeat']} folds × {p['n_repeats']} repeat(s)). "
        f"{p['n_cutoffs_above_threshold']} cutoffs above {limit} are reported separately "
        "and never used for selection. Mean ± std are across folds. "
        f"Intervals are {ci} engine-level bootstrap ({p['bootstrap_resamples']} resamples) "
        "of the pooled metric. PHM is the mean penalty per cutoff.",
        *(
            [
                "",
                f"> Only {p['folds_used']} of {p['folds_available']} folds are scored for every "
                "candidate (some models ran in quick mode), so all candidates are compared on "
                "those common folds.",
            ]
            if p["folds_used"] < p["folds_available"]
            else []
        ),
        "",
        "## Main ranking",
        "",
        "| # | Candidate | RMSE (mean ± std) | RMSE CI | MAE (mean ± std) | PHM (mean ± std) "
        "| ΔRMSE vs best [CI] | Verdict | Rank on all RUL |",
        "| ---: | --- | ---: | --- | ---: | ---: | --- | --- | ---: |",
    ]
    for r in card["ranking"]:
        if r["rank"] == 1:
            delta, verdict = "—", "best"
        else:
            delta = (
                f"{r['rmse_diff_vs_best']:+.2f} [{r['diff_ci_low']:+.2f}, {r['diff_ci_high']:+.2f}]"
            )
            verdict = (
                "indistinguishable from best"
                if r["indistinguishable_from_best"]
                else "worse than best"
            )
        lines.append(
            f"| {r['rank']} | {_name(r)} | {r['rmse_mean']:.2f} ± {r['rmse_std']:.2f} "
            f"| [{r['rmse_ci_low']:.2f}, {r['rmse_ci_high']:.2f}] "
            f"| {r['mae_mean']:.2f} ± {r['mae_std']:.2f} | {r['phm_mean']:.2f} ± {r['phm_std']:.2f} "
            f"| {delta} | {verdict} | {r['rank_all_ruls']} |"
        )
    labels = band_labels(limit)
    lines += [
        "",
        "## Error by true RUL band",
        "",
        f"Bias is predicted − true RUL; negative means the model predicts failure too early. "
        f"The {labels[-1]} band is outside the selection range.",
        "",
        "| Candidate | " + " | ".join(f"{b}: RMSE / bias / n" for b in labels) + " |",
        "| --- | " + " | ".join("---:" for _ in labels) + " |",
    ]
    by_candidate: dict[str, dict[str, dict]] = {}
    for r in card["bands"]:
        by_candidate.setdefault(_name(r), {})[r["rul_band"]] = r
    for r in card["ranking"]:
        cells = []
        for band in labels:
            b = by_candidate[_name(r)].get(band)
            cells.append(f"{b['rmse']:.1f} / {b['bias']:+.1f} / {b['n']}" if b else "—")
        lines.append(f"| {_name(r)} | " + " | ".join(cells) + " |")
    s = card["stability"]
    lines += [
        "",
        "## Ranking stability",
        "",
        f"Each of the {s['n_folds']} folds ranks candidates by main RMSE. Mean Kendall tau "
        f"between {s['n_pairs']} pairs of fold rankings: {s['kendall_tau_mean']:.3f}.",
        "",
        "| Candidate | First places | Mean rank |",
        "| --- | ---: | ---: |",
    ]
    for r in sorted(card["ranking"], key=lambda row: row["mean_rank"]):
        lines.append(f"| {_name(r)} | {r['first_places']} | {r['mean_rank']:.2f} |")
    return "\n".join(lines) + "\n"


def load_predictions(directory: Path) -> pd.DataFrame:
    """Read saved CV predictions (Parquet when present, else CSV)."""
    for suffix, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        path = directory / f"cv_predictions{suffix}"
        if path.is_file():
            return reader(path)
    raise FileNotFoundError(f"No cv_predictions file in {directory}; run scripts/evaluate_cv.py")


def write_benchmark_card(card: dict, directory: Path) -> tuple[Path, Path]:
    """Write ``benchmark_card.json`` and ``benchmark_card.md`` into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    json_path, md_path = directory / "benchmark_card.json", directory / "benchmark_card.md"
    json_path.write_text(json.dumps(card, indent=2, default=_json_default), encoding="utf-8")
    md_path.write_text(render_markdown(card), encoding="utf-8")
    return json_path, md_path


def _json_default(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def make_benchmark_card(directory: Path, protocol: ProtocolConfig, seed: int) -> tuple[Path, Path]:
    """Build and write the card from the saved predictions in ``directory``."""
    card = build_benchmark_card(load_predictions(directory), protocol, seed)
    return write_benchmark_card(card, directory)
