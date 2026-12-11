"""Frozen model-selection rule applied to the benchmark card before any official test scoring."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

CANDIDATE = ["model", "feature_mode", "target"]
# Declared a priori: simpler and faster to train first (measured CV fit time for the deep
# models: MLP 1 s, CNN 8 s, LSTM 60 s, GRU 190 s per fold; the trees are ordered by design).
COMPLEXITY_ORDER = (
    "dummy",
    "linear_regression",
    "mlp",
    "cnn",
    "random_forest",
    "xgboost",
    "lstm",
    "gru",
)
FAMILIES = {
    "linear_regression": "Linear",
    "random_forest": "RF",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "cnn": "CNN",
    "lstm": "LSTM",
    "gru": "GRU",
}
PHM_TIE_TOLERANCE = 0.05
RULE = (
    "a. Rank candidates by mean CV RMSE on cutoffs with true RUL <= selection_max_rul. "
    "b. Candidates whose paired engine-bootstrap RMSE difference to the best has a 95% "
    "interval containing 0 are equal to the best; among the best and its equals, the lowest "
    f"mean per-cutoff PHM penalty wins. c. PHM values within {PHM_TIE_TOLERANCE:.0%} of that "
    "minimum are tied; among tied candidates the simplest and fastest-training family wins "
    f"(order: {', '.join(COMPLEXITY_ORDER)})."
)


def _key(row: pd.Series) -> str:
    return f"{row['model']} · {row['feature_mode']} · {row['target']}"


def select_candidate(ranking: pd.DataFrame) -> dict:
    """Apply the selection rule to a benchmark-card ranking table and explain the outcome."""
    table = ranking.sort_values("rmse_mean", ignore_index=True)
    best = table.iloc[0]
    equal = table.loc[table["indistinguishable_from_best"].astype(bool) | table.index.isin([0])]
    steps = [f"a: lowest mean main RMSE is {_key(best)} ({best['rmse_mean']:.2f})"]
    chosen = best
    if len(equal) > 1:
        floor = equal["phm_mean"].min()
        tied = equal.loc[equal["phm_mean"] <= floor * (1 + PHM_TIE_TOLERANCE)]
        steps.append(
            f"b: {len(equal) - 1} candidate(s) are equal to the best; lowest mean PHM is "
            f"{floor:.2f}, {len(tied)} within the tie tolerance"
        )
        if len(tied) > 1:
            order = tied["model"].map(COMPLEXITY_ORDER.index)
            chosen = tied.loc[order.idxmin()]
            steps.append(f"c: simplest tied family wins: {_key(chosen)}")
        else:
            chosen = tied.iloc[0]
    else:
        steps.append("b: no candidate is equal to the best, so rule a decides")
    return {
        "selected": _key(chosen),
        "selected_fields": {k: str(chosen[k]) for k in CANDIDATE},
        "equal_to_best": [_key(row) for _, row in equal.iterrows()],
        "steps": steps,
    }


def family_best(ranking: pd.DataFrame) -> dict[str, dict]:
    """Best CV variant (lowest mean main RMSE) of every model family."""
    result = {}
    for model, label in FAMILIES.items():
        rows = ranking.loc[ranking["model"].eq(model)].sort_values("rmse_mean")
        if rows.empty:
            continue
        row = rows.iloc[0]
        result[label] = {
            **{k: str(row[k]) for k in CANDIDATE},
            "cv_rmse_mean": float(row["rmse_mean"]),
            "cv_rmse_std": float(row["rmse_std"]),
            "cv_rmse_ci": [float(row["rmse_ci_low"]), float(row["rmse_ci_high"])],
            "cv_phm_mean": float(row["phm_mean"]),
            "cv_rank": int(row["rank"]),
        }
    return result


def median_best_epochs(metrics: pd.DataFrame) -> dict[str, int]:
    """Median early-stopping best epoch over CV folds for each deep model."""
    deep = metrics.dropna(subset=["best_epoch"])
    return {
        name: int(np.ceil(group["best_epoch"].median())) for name, group in deep.groupby("model")
    }


def build_selection(card: dict, metrics: pd.DataFrame) -> dict:
    """Assemble the selection record from the card and CV fold metrics."""
    ranking = pd.DataFrame(card["ranking"])
    ranking = ranking.loc[~ranking["model"].eq("dummy")].reset_index(drop=True)
    outcome = select_candidate(ranking)
    families = family_best(ranking)
    epochs = median_best_epochs(metrics)
    for info in families.values():
        if info["model"] in epochs:
            info["final_epochs"] = epochs[info["model"]]
    return {
        "rule": RULE,
        "selection_max_rul": card["protocol"]["selection_max_rul"],
        "folds_used": card["protocol"]["folds_used"],
        **outcome,
        "family_best": families,
    }


def write_selection(card_path: Path, metrics_path: Path, output: Path) -> dict:
    """Read the card and CV metrics, apply the rule, and write ``selection.json``."""
    card = json.loads(card_path.read_text(encoding="utf-8"))
    selection = build_selection(card, pd.read_csv(metrics_path))
    output.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return selection
