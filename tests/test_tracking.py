"""Tests for local MLflow tracking isolation, CLI parity, and historical backfill (ADR 024)."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aeropredict.config import load_data_config, load_training_config
from aeropredict.data.ingestion import COLUMNS
from aeropredict.evaluation.cross_validation import run_cv
from aeropredict.tracking.backfill import run_backfill


def _write_synthetic_fd001(raw_dir: Path, n_engines: int = 100, seed: int = 7) -> None:
    """Write a small valid synthetic train_FD001.txt (never touches official test files)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, n_engines + 1):
        life = int(rng.integers(25, 35))
        for cycle in range(1, life + 1):
            wear = cycle / life
            sensors = rng.normal(scale=0.1, size=21)
            sensors[1] += 2.0 * wear
            sensors[3] -= 1.5 * wear
            rows.append((unit, cycle, 0.0, 0.0, 100.0, *sensors))
    frame = pd.DataFrame(rows, columns=COLUMNS)
    text = frame.to_csv(sep=" ", header=False, index=False, lineterminator="\n")
    (raw_dir / "train_FD001.txt").write_text(text, encoding="utf-8")


def _write_synthetic_metrics_tree(metrics_root: Path) -> dict[str, dict[str, float]]:
    """Populate a miniature ADR 006-023 metrics directory and return expected exact floats."""
    fd001 = metrics_root / "FD001"
    fd003 = metrics_root / "FD003"
    fd001.mkdir(parents=True, exist_ok=True)
    fd003.mkdir(parents=True, exist_ok=True)

    gru_rmse = 17.329125279951732
    gru_phm = 5.269203131425313
    gru_band_0_30 = 5.491234567890123
    rf_cost = 0.005092686901609
    rf_diff = -2.075682454e-06
    reload_diff = 9.934107467302056e-06

    (fd001 / "benchmark_card.json").write_text(
        json.dumps(
            {
                "protocol": {
                    "name": "repeated_group_cv",
                    "n_folds": 5,
                    "n_repeats": 3,
                    "selection_max_rul": 150,
                },
                "best": {"model": "gru", "feature_mode": "window", "target": "piecewise"},
                "stability": {"mean_kendall_tau": 0.873123456789, "fold_pairs": 105, "folds": 15},
                "ranking": [
                    {
                        "rank": 1,
                        "model": "gru",
                        "feature_mode": "window",
                        "target": "piecewise",
                        "rmse_mean": gru_rmse,
                        "rmse_std": 1.5340763616856223,
                        "mae_mean": 13.309382006655797,
                        "phm_mean": gru_phm,
                        "rmse_diff_vs_best": 0.0,
                        "indistinguishable_from_best": False,
                    },
                    {
                        "rank": 2,
                        "model": "xgboost",
                        "feature_mode": "temporal",
                        "target": "piecewise",
                        "rmse_mean": 19.58123456789012,
                        "rmse_std": 1.72,
                        "mae_mean": 14.5,
                        "phm_mean": 6.1,
                        "rmse_diff_vs_best": 2.26,
                        "indistinguishable_from_best": False,
                    },
                ],
                "bands": [
                    {
                        "model": "gru",
                        "feature_mode": "window",
                        "target": "piecewise",
                        "rul_band": "0-30",
                        "n": 209,
                        "bias": 1.3125,
                        "rmse": gru_band_0_30,
                    },
                    {
                        "model": "gru",
                        "feature_mode": "window",
                        "target": "piecewise",
                        "rul_band": "150+",
                        "n": 285,
                        "bias": -54.125,
                        "rmse": 58.25,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    (fd001 / "day2_final.json").write_text(
        json.dumps(
            {
                "selected": "gru · window · piecewise",
                "selected_family": "GRU",
                "bundle_reload_max_abs_difference": reload_diff,
                "seeds": [42, 43, 44],
                "official_test_engines": 100,
                "test_rul_range": [7, 145],
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "family": "GRU",
                "model": "gru",
                "feature_mode": "window",
                "target": "piecewise",
                "mae": 11.08123456789,
                "rmse": 15.190987654321,
                "r2": 0.87123456789,
                "phm_score": 381.012345,
                "rmse_0-30": 3.21,
                "rmse_30-80": 19.76,
                "rmse_80-150": 16.53,
                "cv_rmse": gru_rmse,
                "epochs": 26,
                "seeds": "42,43,44",
                "rmse_seed_std": 0.25,
                "rmse_seed_min": 15.28,
                "rmse_seed_max": 15.83,
            }
        ]
    ).to_csv(fd001 / "day2_official_test_metrics.csv", index=False)

    (fd001 / "conformal_cv.json").write_text(
        json.dumps(
            {
                "selection_model": "gru",
                "results": {
                    "gru": [
                        {
                            "method": "m1_symmetric",
                            "level": 0.9,
                            "band": "le150",
                            "folds": 15,
                            "n": 1215,
                            "coverage": 0.908123456789,
                            "coverage_std": 0.037,
                            "width": 58.3125,
                            "width_std": 2.4,
                            "danger": 0.036,
                            "danger_std": 0.029,
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    (fd001 / "day4_conformal_test.json").write_text(
        json.dumps(
            {
                "method": "m4_normalized",
                "model": "gru",
                "endpoints": 100,
                "calibration_cutoffs": 1215,
                "calibration_engine_weight": 100.0,
                "levels": [0.8, 0.9],
                "metrics": {
                    "90": {
                        "le150": {"n": 100, "coverage": 0.92, "width": 53.9125, "danger": 0.02},
                        "0-30": {"n": 25, "coverage": 1.0, "width": 17.4375, "danger": 0.0},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    (fd003 / "transfer_card.json").write_text(
        json.dumps(
            {
                "source": "FD001",
                "target": "FD003",
                "selection_max_rul": 150,
                "bootstrap_resamples": 2000,
                "families": {
                    "gru": {
                        "transfer_rmse": 35.3168189608102,
                        "in_domain_rmse": 17.94751467720345,
                        "penalty": 17.369304283606752,
                    }
                },
                "clusters": {"A": {"engines": 57}, "B": {"engines": 43}},
                "conformal_shift": {"coverage_90": 0.692},
            }
        ),
        encoding="utf-8",
    )

    (fd001 / "cost_ranking.json").write_text(
        json.dumps(
            {
                "settings": {"ratio": 10, "lead": 10},
                "correlations": {
                    "overall_rmse": 0.5714285714285715,
                    "near_failure_rmse": 0.523809523809524,
                    "families": 8,
                },
                "timings": {"prediction_seconds": 5102.5, "simulation_seconds": 15.9},
                "sensitivity": [{"lead": 5, "ratio": 10, "spread": 0.00118}],
                "primary": [
                    {
                        "lead": 10,
                        "ratio": 10.0,
                        "policy": "P2",
                        "model": "random_forest",
                        "cost_per_cycle": rf_cost,
                        "cost_ci_low": 0.004888881977681,
                        "cost_ci_high": 0.005321144366776,
                        "failures": 0,
                        "wasted_life": 9.95,
                        "fallback_share": 0.0,
                        "gru_difference": rf_diff,
                        "feature_mode": "temporal",
                        "target": "piecewise",
                        "cv_rmse": 20.503274300743666,
                        "near_failure_rmse": 10.5761706236511,
                        "cost_rank": 1.0,
                    }
                ],
                "sensitivity_cells": [
                    {
                        "lead": 5,
                        "ratio": 10.0,
                        "policy": "P2",
                        "model": "random_forest",
                        "cost_per_cycle": 0.00509,
                        "failures": 0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    return {
        "benchmark_gru": {
            "rmse_mean": gru_rmse,
            "phm_mean": gru_phm,
            "band_0-30_rmse": gru_band_0_30,
            "band_150_plus_rmse": 58.25,
        },
        "day2_parent": {"bundle_reload_max_abs_difference": reload_diff},
        "cost_rf": {"primary_cost_per_cycle": rf_cost, "primary_gru_difference": rf_diff},
    }


def test_core_package_imports_without_mlflow() -> None:
    """Core package and tracking modules import cleanly even when mlflow is absent."""
    code = (
        "import importlib.abc, sys\n"
        "class BlockMlops(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        root = fullname.split('.')[0]\n"
        "        if root in {'mlflow', 'optuna'}:\n"
        "            raise ImportError(f'blocked {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockMlops())\n"
        "import aeropredict\n"
        "import aeropredict.config\n"
        "import aeropredict.evaluation.cross_validation\n"
        "import aeropredict.tracking\n"
        "import aeropredict.tracking.backfill\n"
        "import aeropredict.tracking.live\n"
        "from aeropredict.tracking.mlflow_utils import require_mlflow\n"
        "try:\n"
        "    require_mlflow()\n"
        "    raise SystemExit('expected ImportError')\n"
        "except ImportError as exc:\n"
        "    assert 'mlops' in str(exc), str(exc)\n"
        "    print('ok')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_mlflow_imports_confined_to_tracking_package() -> None:
    """No module outside src/aeropredict/tracking/ may import mlflow."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "aeropredict"
    banned = ("import mlflow", "from mlflow")
    for path in src_root.rglob("*.py"):
        if "tracking" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        assert not any(token in text for token in banned), path


def _read_predictions(metrics_dir: Path) -> pd.DataFrame:
    parquet = metrics_dir / "cv_predictions.parquet"
    if parquet.is_file():
        return pd.read_parquet(parquet)
    return pd.read_csv(metrics_dir / "cv_predictions.csv")


def test_evaluate_cv_outputs_unchanged_without_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running evaluate_cv with --mlflow off matches direct run_cv outputs identically."""
    import scripts.evaluate_cv as eval_cv_script

    raw_dir = tmp_path / "raw"
    _write_synthetic_fd001(raw_dir, n_engines=100, seed=11)

    base_data = load_data_config("FD001")
    base_config = load_training_config()
    small_protocol = dataclasses.replace(
        base_config.protocol,
        n_folds=2,
        n_repeats=1,
        cutoffs_per_engine=2,
        cutoff_rul_range=(5, 22),
        bootstrap_resamples=100,
    )
    small_config = dataclasses.replace(base_config, protocol=small_protocol)

    direct_artifacts = tmp_path / "direct_artifacts"
    direct_data = dataclasses.replace(base_data, raw_dir=raw_dir, artifacts_dir=direct_artifacts)
    run_cv(direct_data, small_config, models=("dummy", "linear_regression"))

    cli_artifacts = tmp_path / "cli_artifacts"
    cli_data = dataclasses.replace(base_data, raw_dir=raw_dir, artifacts_dir=cli_artifacts)

    monkeypatch.setattr(eval_cv_script, "load_data_config", lambda _subset: cli_data)
    monkeypatch.setattr(eval_cv_script, "load_training_config", lambda: small_config)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_cv.py", "--subset", "FD001", "--models", "dummy", "linear_regression"],
    )
    eval_cv_script.main()

    assert not (tmp_path / "mlflow.db").exists()
    pd.testing.assert_frame_equal(
        _read_predictions(direct_data.metrics_dir()),
        _read_predictions(cli_data.metrics_dir()),
    )
    for name in ("cv_metrics.csv", "cv_summary.csv", "cv_bands.csv"):
        left = pd.read_csv(direct_data.metrics_dir() / name)
        right = pd.read_csv(cli_data.metrics_dir() / name)
        pd.testing.assert_frame_equal(left, right)


def test_evaluate_cv_with_mlflow_flag_logs_and_keeps_outputs_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With --mlflow enabled, CV outputs match --mlflow off and runs are logged to SQLite."""
    mlflow = pytest.importorskip("mlflow")
    import scripts.evaluate_cv as eval_cv_script

    raw_dir = tmp_path / "raw"
    _write_synthetic_fd001(raw_dir, n_engines=100, seed=13)

    base_data = load_data_config("FD001")
    base_config = load_training_config()
    small_protocol = dataclasses.replace(
        base_config.protocol,
        n_folds=2,
        n_repeats=1,
        cutoffs_per_engine=2,
        cutoff_rul_range=(5, 22),
        bootstrap_resamples=100,
    )
    small_config = dataclasses.replace(base_config, protocol=small_protocol)

    off_data = dataclasses.replace(base_data, raw_dir=raw_dir, artifacts_dir=tmp_path / "off")
    on_data = dataclasses.replace(base_data, raw_dir=raw_dir, artifacts_dir=tmp_path / "on")
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    monkeypatch.setattr(eval_cv_script, "load_training_config", lambda: small_config)
    monkeypatch.setattr(eval_cv_script, "load_data_config", lambda _subset: off_data)
    monkeypatch.setattr(
        sys, "argv", ["evaluate_cv.py", "--subset", "FD001", "--models", "linear_regression"]
    )
    eval_cv_script.main()

    monkeypatch.setattr(eval_cv_script, "load_data_config", lambda _subset: on_data)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_cv.py",
            "--subset",
            "FD001",
            "--models",
            "linear_regression",
            "--mlflow",
            "--mlflow-uri",
            tracking_uri,
        ],
    )
    eval_cv_script.main()

    pd.testing.assert_frame_equal(
        _read_predictions(off_data.metrics_dir()),
        _read_predictions(on_data.metrics_dir()),
    )
    for name in ("cv_metrics.csv", "cv_summary.csv", "cv_bands.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(off_data.metrics_dir() / name),
            pd.read_csv(on_data.metrics_dir() / name),
        )

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("cv-fd001")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    # 1 parent + 4 linear_regression variants (snapshot/temporal x linear/piecewise)
    assert len(runs) == 5
    parent_runs = [r for r in runs if r.data.tags.get("run_role") == "parent"]
    child_runs = [r for r in runs if r.data.tags.get("run_role") == "child"]
    assert len(parent_runs) == 1
    assert len(child_runs) == 4
    assert parent_runs[0].data.tags["official_test_opened"] == "false"
    assert "git_commit" in parent_runs[0].data.tags
    assert "duration_seconds" in parent_runs[0].data.metrics
    assert "rmse_mean" in child_runs[0].data.metrics
    fold_history = client.get_metric_history(child_runs[0].info.run_id, "fold_rmse")
    assert len(fold_history) == 2


def test_backfill_is_idempotent(tmp_path: Path) -> None:
    """Running backfill twice creates zero duplicate runs and reports missing subsets."""
    mlflow = pytest.importorskip("mlflow")
    metrics_root = tmp_path / "artifacts" / "metrics"
    _write_synthetic_metrics_tree(metrics_root)
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_uri = (tmp_path / "mlruns").as_uri()

    first = run_backfill(
        metrics_root=metrics_root,
        tracking_uri=tracking_uri,
        artifact_location=artifact_uri,
        repo_root=tmp_path,
    )
    assert first.experiments_processed == 6
    assert first.runs_created > 0
    assert first.runs_reused == 0
    assert first.mismatches == ()
    skipped_names = {item.experiment_name for item in first.skipped}
    assert "operating-conditions-fd002" in skipped_names
    assert "operating-conditions-fd004" in skipped_names

    second = run_backfill(
        metrics_root=metrics_root,
        tracking_uri=tracking_uri,
        artifact_location=artifact_uri,
        repo_root=tmp_path,
    )
    assert second.experiments_processed == first.experiments_processed
    assert second.runs_created == 0
    assert second.runs_reused == first.runs_created
    assert second.metrics_verified == first.metrics_verified
    assert second.mismatches == ()

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    total_logged = sum(
        len(client.search_runs(experiment_ids=[exp.experiment_id]))
        for exp in client.search_experiments()
        if exp.name != "Default"
    )
    assert total_logged == first.runs_created


def test_backfilled_metrics_match_source_exactly(tmp_path: Path) -> None:
    """Every backfilled metric matches its source JSON/CSV value with zero difference."""
    mlflow = pytest.importorskip("mlflow")
    metrics_root = tmp_path / "artifacts" / "metrics"
    expected = _write_synthetic_metrics_tree(metrics_root)
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_uri = (tmp_path / "mlruns").as_uri()

    report = run_backfill(
        metrics_root=metrics_root,
        tracking_uri=tracking_uri,
        artifact_location=artifact_uri,
        repo_root=tmp_path,
    )
    assert report.mismatches == ()
    assert report.metrics_verified > 0

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)

    def _find_run(exp_name: str, variant: str) -> Any:
        exp = client.get_experiment_by_name(exp_name)
        assert exp is not None
        matches = [
            r
            for r in client.search_runs(experiment_ids=[exp.experiment_id])
            if r.data.tags.get("variant") == variant
        ]
        assert len(matches) == 1
        return matches[0]

    gru_run = _find_run("benchmark-card-fd001", "gru · window · piecewise")
    assert gru_run.data.tags["source"] == "backfill"
    assert gru_run.data.tags["adr"] == "ADR 007"
    assert gru_run.data.tags["official_test_opened"] == "false"
    assert "source_sha256" in gru_run.data.tags
    for key, val in expected["benchmark_gru"].items():
        assert abs(gru_run.data.metrics[key] - val) == 0.0

    day2_exp = client.get_experiment_by_name("day2-official-test-fd001")
    assert day2_exp is not None
    day2_runs = client.search_runs(experiment_ids=[day2_exp.experiment_id])
    day2_parent = next(r for r in day2_runs if r.data.tags.get("run_role") == "parent")
    assert day2_parent.data.tags["official_test_opened"] == "true"
    assert (
        abs(
            day2_parent.data.metrics["bundle_reload_max_abs_difference"]
            - expected["day2_parent"]["bundle_reload_max_abs_difference"]
        )
        == 0.0
    )

    rf_run = _find_run("cost-ranking-fd001", "random_forest · temporal · piecewise")
    assert rf_run.data.tags["official_test_opened"] == "false"
    for key, val in expected["cost_rf"].items():
        assert abs(rf_run.data.metrics[key] - val) == 0.0
