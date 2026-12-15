"""Opt-in live MLflow run logging for evaluation scripts (ADR 024).

These helpers are invoked only when a CLI script receives ``--mlflow``. When the
flag is omitted, evaluation scripts do not import this module or ``mlflow``.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from aeropredict.config import DataConfig, TrainingConfig
from aeropredict.tracking.mlflow_utils import (
    create_logged_run,
    ensure_experiment,
    git_metadata,
    is_finite_number,
    sanitize_metric_name,
    source_file_tags,
)


def _cv_adr(
    models: Sequence[str],
    operating_conditions: str,
    label_cap: str,
) -> str:
    if label_cap == "onset":
        return "ADR 019"
    if operating_conditions == "normalized":
        return "ADR 015"
    if any(m.startswith("zs2_") for m in models):
        return "ADR 014"
    if any(m.startswith("zs_") for m in models):
        return "ADR 013"
    if any(m in {"transformer", "patchtst"} for m in models):
        return "ADR 010"
    if "cnn_v2" in models:
        return "ADR 009"
    if any(m in {"mlp", "lstm", "gru", "cnn"} for m in models):
        return "ADR 007"
    return "ADR 006"


def _model_config_params(config: TrainingConfig, model: str) -> dict[str, Any]:
    params: dict[str, Any] = {
        "seed": config.seed,
        "rul_cap": config.rul_cap,
        "protocol_name": config.protocol.name,
        "n_folds": config.protocol.n_folds,
        "n_repeats": config.protocol.n_repeats,
        "cutoffs_per_engine": config.protocol.cutoffs_per_engine,
        "selection_max_rul": config.protocol.selection_max_rul,
    }
    base_model = model.removesuffix("_temporal_onset").removesuffix("_onset")
    if base_model == "random_forest":
        params.update({f"rf_{k}": v for k, v in config.random_forest.items()})
    elif base_model == "xgboost":
        params.update({f"xgb_{k}": v for k, v in config.xgboost.items()})
    elif base_model in config.deep.models:
        params["deep_window"] = config.deep.window
        params["deep_max_epochs"] = config.deep.max_epochs
        params["deep_patience"] = config.deep.patience
        params["deep_batch_size"] = config.deep.batch_size
        params["deep_lr"] = config.deep.learning_rate
        params["deep_weight_decay"] = config.deep.weight_decay
        params["deep_train_window_stride"] = config.deep.train_window_stride
        params.update({f"arch_{k}": v for k, v in config.deep.models[base_model].items()})
    return params


def log_cv_run(
    *,
    data: DataConfig,
    config: TrainingConfig,
    models: Sequence[str],
    operating_conditions: str,
    label_cap: str,
    results: Mapping[str, pd.DataFrame] | None,
    duration_seconds: float,
    card_paths: Sequence[Path] = (),
    tracking_uri: str | None = None,
    repo_root: Path | None = None,
) -> str:
    """Log one ``evaluate_cv.py`` execution (parent + candidate child runs) to MLflow."""
    subset = data.subset
    experiment_id = ensure_experiment(
        f"cv-{subset.lower()}",
        tracking_uri=tracking_uri,
        repo_root=repo_root,
    )
    adr = _cv_adr(models, operating_conditions, label_cap)
    git_tags = git_metadata(repo_root=repo_root)
    metrics_dir = data.metrics_dir()
    suffix = "" if config.protocol.name == "repeated_group_cv" else f"_{config.protocol.name}"
    output_files = [
        metrics_dir / f"cv_metrics{suffix}.csv",
        metrics_dir / f"cv_summary{suffix}.csv",
        metrics_dir / f"cv_bands{suffix}.csv",
        *card_paths,
    ]
    out_tags, _ = source_file_tags(output_files, repo_root=repo_root)

    parent_tags = {
        "source": "live",
        "run_role": "parent",
        "adr": adr,
        "subset": subset,
        "family": "all",
        "variant": ",".join(models),
        "protocol": config.protocol.name,
        "official_test_opened": "false",
        **git_tags,
        **out_tags,
    }
    parent_params: dict[str, Any] = {
        "subset": subset,
        "models": list(models),
        "operating_conditions": operating_conditions,
        "label_cap": label_cap,
        "seed": config.seed,
        **dataclasses.asdict(config.protocol),
    }
    parent_metrics: dict[str, float] = {"duration_seconds": float(duration_seconds)}

    card_ranking: dict[tuple[str, str, str], dict[str, Any]] = {}
    card_bands: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    card_json = next((p for p in card_paths if p.suffix == ".json" and p.exists()), None)
    if card_json is not None:
        card = json.loads(card_json.read_text(encoding="utf-8"))
        for row in card.get("ranking", []):
            key = (str(row["model"]), str(row["feature_mode"]), str(row["target"]))
            card_ranking[key] = row
        for row in card.get("bands", []):
            key = (str(row["model"]), str(row["feature_mode"]), str(row["target"]))
            card_bands.setdefault(key, []).append(row)

    parent_id = create_logged_run(
        experiment_id,
        f"evaluate_cv · {subset} · {','.join(models)}",
        tags=parent_tags,
        params=parent_params,
        metrics=parent_metrics,
        tracking_uri=tracking_uri,
        repo_root=repo_root,
    )

    if results is None:
        return parent_id

    metrics_df = results["metrics"]
    summary_df = results["summary"]
    bands_df = results["bands"]
    requested_models = set(models)
    if label_cap == "onset":
        requested_models = {
            "xgboost_temporal_onset" if m == "xgboost" else f"{m}_onset" for m in models
        }

    for (model, feature_mode, target), fold_rows in metrics_df.groupby(
        ["model", "feature_mode", "target"], sort=True
    ):
        model_s, mode_s, target_s = str(model), str(feature_mode), str(target)
        if model_s not in requested_models:
            continue
        variant = f"{model_s} · {mode_s} · {target_s}"
        child_metrics: dict[str, float] = {"duration_seconds": float(duration_seconds)}
        step_metrics: list[tuple[str, float, int]] = []

        ordered = fold_rows.sort_values(["repeat", "fold"])
        for row in ordered.to_dict(orient="records"):
            step = int(row["repeat"]) * int(config.protocol.n_folds) + int(row["fold"])
            for col in ("rmse", "mae", "r2", "phm_score", "fit_seconds", "epochs", "best_epoch"):
                if col in row and is_finite_number(row[col]):
                    step_metrics.append((f"fold_{col}", float(row[col]), step))

        if "fit_seconds" in fold_rows.columns:
            valid_fit = fold_rows["fit_seconds"].dropna()
            if not valid_fit.empty:
                child_metrics["total_fit_seconds"] = float(valid_fit.sum())

        sum_match = summary_df[
            (summary_df["model"] == model_s)
            & (summary_df["feature_mode"] == mode_s)
            & (summary_df["target"] == target_s)
        ]
        if not sum_match.empty:
            srow = sum_match.iloc[0].to_dict()
            for col, val in srow.items():
                if col not in {"model", "feature_mode", "target"} and is_finite_number(val):
                    child_metrics[sanitize_metric_name(f"cv_{col}")] = float(val)

        ckey = (model_s, mode_s, target_s)
        if ckey in card_ranking:
            for col, val in card_ranking[ckey].items():
                if is_finite_number(val):
                    child_metrics[sanitize_metric_name(col)] = float(val)
        for brow in card_bands.get(ckey, ()):
            band = str(brow["rul_band"])
            for col in ("rmse", "bias", "n"):
                if is_finite_number(brow.get(col)):
                    child_metrics[sanitize_metric_name(f"band_{band}_{col}")] = float(brow[col])

        band_match = bands_df[
            (bands_df["model"] == model_s)
            & (bands_df["feature_mode"] == mode_s)
            & (bands_df["target"] == target_s)
        ]
        for brow in band_match.to_dict(orient="records"):
            band = str(brow.get("rul_band", ""))
            for col in ("rmse", "mae", "bias", "phm_score"):
                if col in brow and is_finite_number(brow[col]):
                    key = sanitize_metric_name(f"cv_band_{band}_{col}")
                    child_metrics[key] = float(brow[col])

        child_tags = {
            "source": "live",
            "run_role": "child",
            "adr": adr,
            "subset": subset,
            "family": model_s.removesuffix("_temporal_onset").removesuffix("_onset"),
            "variant": variant,
            "protocol": config.protocol.name,
            "official_test_opened": "false",
            **git_tags,
            **out_tags,
        }
        child_params = {
            "model": model_s,
            "feature_mode": mode_s,
            "target": target_s,
            "operating_conditions": operating_conditions,
            "label_cap": label_cap,
            **_model_config_params(config, model_s),
        }
        create_logged_run(
            experiment_id,
            variant,
            tags=child_tags,
            params=child_params,
            metrics=child_metrics,
            step_metrics=step_metrics,
            parent_run_id=parent_id,
            tracking_uri=tracking_uri,
            repo_root=repo_root,
        )

    return parent_id


def log_conformal_run(
    *,
    data: DataConfig,
    selection_v1: Mapping[str, Any],
    selection_v2: Mapping[str, Any],
    duration_seconds: float,
    tracking_uri: str | None = None,
    repo_root: Path | None = None,
) -> str:
    """Log one ``evaluate_conformal.py`` execution (ADR 011 & ADR 016 CV) to MLflow."""
    subset = data.subset
    experiment_id = ensure_experiment(
        f"conformal-cv-{subset.lower()}",
        tracking_uri=tracking_uri,
        repo_root=repo_root,
    )
    git_tags = git_metadata(repo_root=repo_root)
    metrics_dir = data.metrics_dir()
    output_files = [
        metrics_dir / "conformal_cv.json",
        metrics_dir / "conformal_selection.json",
        metrics_dir / "conformal_v2_cv.json",
        metrics_dir / "conformal_v2_selection.json",
    ]
    out_tags, _ = source_file_tags(output_files, repo_root=repo_root)

    parent_id = create_logged_run(
        experiment_id,
        f"evaluate_conformal · {subset}",
        tags={
            "source": "live",
            "run_role": "parent",
            "adr": "ADR 011, ADR 016",
            "subset": subset,
            "family": "all",
            "variant": f"v1={selection_v1.get('selected')}, v2={selection_v2.get('selected')}",
            "protocol": "cross_conformal_cv",
            "official_test_opened": "false",
            **git_tags,
            **out_tags,
        },
        params={
            "v1_selected": selection_v1.get("selected"),
            "v2_selected": selection_v2.get("selected"),
            "selection_model": selection_v2.get("selection_model", "gru"),
        },
        metrics={"duration_seconds": float(duration_seconds)},
        tracking_uri=tracking_uri,
        repo_root=repo_root,
    )

    for version, adr, cv_name in (
        ("v1", "ADR 011", "conformal_cv.json"),
        ("v2", "ADR 016", "conformal_v2_cv.json"),
    ):
        cv_path = metrics_dir / cv_name
        if not cv_path.exists():
            continue
        cv_data = json.loads(cv_path.read_text(encoding="utf-8"))
        for model, rows in cv_data.get("results", {}).items():
            grouped: dict[str, list[dict[str, Any]]] = {}
            for row in rows:
                grouped.setdefault(str(row["method"]), []).append(row)
            for method, method_rows in grouped.items():
                c_metrics: dict[str, float] = {}
                for row in method_rows:
                    lvl = int(round(float(row["level"]) * 100))
                    band = str(row["band"])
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
                        if is_finite_number(row.get(field)):
                            key = sanitize_metric_name(f"L{lvl}_{band}_{field}")
                            c_metrics[key] = float(row[field])
                create_logged_run(
                    experiment_id,
                    f"{version} · {model} · {method}",
                    tags={
                        "source": "live",
                        "run_role": "child",
                        "adr": adr,
                        "subset": subset,
                        "family": str(model),
                        "variant": f"{version} · {model} · {method}",
                        "protocol": "cross_conformal_cv",
                        "official_test_opened": "false",
                        **git_tags,
                        **out_tags,
                    },
                    params={"version": version, "model": model, "method": method},
                    metrics=c_metrics,
                    parent_run_id=parent_id,
                    tracking_uri=tracking_uri,
                    repo_root=repo_root,
                )

    return parent_id


def log_cost_ranking_run(
    *,
    metrics_dir: Path,
    stage: str,
    budget_minutes: float,
    duration_seconds: float,
    tracking_uri: str | None = None,
    repo_root: Path | None = None,
) -> str:
    """Log one ``evaluate_cost_ranking.py`` execution (ADR 022) to MLflow."""
    experiment_id = ensure_experiment(
        "cost-ranking-fd001",
        tracking_uri=tracking_uri,
        repo_root=repo_root,
    )
    git_tags = git_metadata(repo_root=repo_root)
    ranking_path = metrics_dir / "cost_ranking.json"
    meta_path = metrics_dir / "cost_ranking_prediction_meta.json"
    out_tags, _ = source_file_tags([ranking_path, meta_path], repo_root=repo_root)

    parent_metrics: dict[str, float] = {"duration_seconds": float(duration_seconds)}
    parent_params: dict[str, Any] = {"stage": stage, "budget_minutes": budget_minutes}
    ranking_data: dict[str, Any] = {}
    if ranking_path.exists():
        ranking_data = json.loads(ranking_path.read_text(encoding="utf-8"))
        for key, val in ranking_data.get("correlations", {}).items():
            if is_finite_number(val):
                parent_metrics[sanitize_metric_name(f"corr_{key}")] = float(val)
        parent_params.update(ranking_data.get("settings", {}))

    parent_id = create_logged_run(
        experiment_id,
        f"evaluate_cost_ranking · FD001 · {stage}",
        tags={
            "source": "live",
            "run_role": "parent",
            "adr": "ADR 022",
            "subset": "FD001",
            "family": "all",
            "variant": f"cost_ranking_{stage}",
            "protocol": "repeat0_5folds_cost_grid",
            "official_test_opened": "false",
            **git_tags,
            **out_tags,
        },
        params=parent_params,
        metrics=parent_metrics,
        tracking_uri=tracking_uri,
        repo_root=repo_root,
    )

    for row in ranking_data.get("primary", []):
        model = str(row["model"])
        feature_mode = str(row.get("feature_mode", ""))
        target = str(row.get("target", ""))
        variant = f"{model} · {feature_mode} · {target}".strip(" ·")
        c_metrics: dict[str, float] = {}
        for key, val in row.items():
            if is_finite_number(val):
                c_metrics[sanitize_metric_name(f"primary_{key}")] = float(val)
        create_logged_run(
            experiment_id,
            variant,
            tags={
                "source": "live",
                "run_role": "child",
                "adr": "ADR 022",
                "subset": "FD001",
                "family": model,
                "variant": variant,
                "protocol": "repeat0_5folds_cost_grid",
                "official_test_opened": "false",
                **git_tags,
                **out_tags,
            },
            params={"model": model, "feature_mode": feature_mode, "target": target},
            metrics=c_metrics,
            parent_run_id=parent_id,
            tracking_uri=tracking_uri,
            repo_root=repo_root,
        )

    return parent_id
