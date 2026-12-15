"""Local MLflow tracking helpers with lazy imports and provenance metadata.

Every ``mlflow`` import in the repository lives inside ``aeropredict.tracking``.
When ``mlflow`` is not installed, calling tracking functions raises a clear
``ImportError`` pointing to the optional ``mlops`` dependency group.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from aeropredict.config import project_root

DEFAULT_DB_NAME = "mlflow.db"
DEFAULT_ARTIFACT_DIR = "mlruns"

_METRIC_INVALID_RE = re.compile(r"[^A-Za-z0-9_\-. /:]")
_MAX_PARAM_LEN = 500
_MAX_TAG_LEN = 5000


def require_mlflow() -> Any:
    """Import and return ``mlflow``, or raise a clear installation error."""
    try:
        import mlflow
    except ImportError as exc:
        raise ImportError(
            "MLflow is not installed. Install the optional mlops dependencies with: "
            'python -m pip install -e ".[mlops]"'
        ) from exc
    return mlflow


def default_tracking_uri(repo_root: Path | None = None) -> str:
    """Return the local SQLite MLflow tracking URI at the repository root."""
    root = (repo_root or project_root()).resolve()
    return f"sqlite:///{(root / DEFAULT_DB_NAME).as_posix()}"


def default_artifact_uri(repo_root: Path | None = None) -> str:
    """Return the local ``mlruns/`` artifact root URI."""
    root = (repo_root or project_root()).resolve()
    return (root / DEFAULT_ARTIFACT_DIR).as_uri()


def configure_tracking(
    tracking_uri: str | None = None,
    repo_root: Path | None = None,
) -> str:
    """Configure MLflow to use the local SQLite backend and return its URI."""
    mlflow = require_mlflow()
    uri = tracking_uri or default_tracking_uri(repo_root)
    mlflow.set_tracking_uri(uri)
    return uri


def ensure_experiment(
    name: str,
    tracking_uri: str | None = None,
    artifact_location: str | None = None,
    repo_root: Path | None = None,
) -> str:
    """Return the ID of a local MLflow experiment, creating it if absent."""
    mlflow = require_mlflow()
    uri = configure_tracking(tracking_uri, repo_root=repo_root)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    existing = client.get_experiment_by_name(name)
    if existing is not None:
        return str(existing.experiment_id)
    artifact_root = artifact_location or default_artifact_uri(repo_root)
    return str(client.create_experiment(name=name, artifact_location=artifact_root))


def git_metadata(repo_root: Path | None = None) -> dict[str, str]:
    """Return the current Git commit SHA and working-tree dirty flag."""
    cwd = (repo_root or project_root()).resolve()
    sha = _run_git(["rev-parse", "HEAD"], cwd) or "unknown"
    status = _run_git(["status", "--porcelain"], cwd)
    dirty = "unknown" if status is None else ("true" if bool(status.strip()) else "false")
    return {"git_commit": sha, "git_dirty": dirty}


def _run_git(args: list[str], cwd: Path) -> str | None:
    """Run a read-only git command and return stdout, or None on failure."""
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_repo_path(path: Path, repo_root: Path | None = None) -> str:
    """Return a POSIX path relative to ``repo_root`` when possible."""
    root = (repo_root or project_root()).resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()


def source_file_tags(
    paths: Sequence[Path],
    repo_root: Path | None = None,
) -> tuple[dict[str, str], str]:
    """Build path and SHA-256 provenance tags and a combined digest for files."""
    tags: dict[str, str] = {}
    hasher = hashlib.sha256()
    existing = [path for path in paths if path.exists()]
    rel_paths: list[str] = []
    for index, path in enumerate(existing):
        rel = relative_repo_path(path, repo_root=repo_root)
        digest = file_sha256(path)
        rel_paths.append(rel)
        tags[f"source_file_{index}"] = rel
        tags[f"source_sha256_{index}"] = digest
        hasher.update(f"{rel}:{digest}\n".encode())
    if existing:
        tags["source_files"] = ", ".join(rel_paths)
        combined = hasher.hexdigest()
        tags["source_sha256"] = combined
    else:
        combined = ""
    return tags, combined


def sanitize_metric_name(name: str) -> str:
    """Normalize a metric key to the character set accepted by MLflow."""
    cleaned = name.replace("+", "_plus")
    cleaned = _METRIC_INVALID_RE.sub("_", cleaned)
    return cleaned.strip()


def is_finite_number(value: Any) -> bool:
    """Return True if ``value`` is an int or float (not bool) and finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def stringify_param(value: Any) -> str:
    """Format a parameter value cleanly for MLflow parameter storage."""
    if isinstance(value, (dict, list, tuple)):
        text = json.dumps(value, sort_keys=True)
    else:
        text = str(value)
    return text[:_MAX_PARAM_LEN]


def stringify_tag(value: Any) -> str:
    """Format a tag value cleanly for MLflow tag storage."""
    text = str(value)
    return text[:_MAX_TAG_LEN]


def find_run_by_tag(
    experiment_id: str,
    tag_key: str,
    tag_value: str,
    tracking_uri: str | None = None,
    repo_root: Path | None = None,
) -> str | None:
    """Return the active run ID matching an exact tag key/value, if any."""
    mlflow = require_mlflow()
    uri = configure_tracking(tracking_uri, repo_root=repo_root)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    escaped = tag_value.replace("'", "\\'")
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.`{tag_key}` = '{escaped}'",
        max_results=1,
    )
    if not runs:
        return None
    return str(runs[0].info.run_id)


def create_logged_run(
    experiment_id: str,
    run_name: str,
    *,
    tags: Mapping[str, Any] | None = None,
    params: Mapping[str, Any] | None = None,
    metrics: Mapping[str, float] | None = None,
    step_metrics: Sequence[tuple[str, float, int]] | None = None,
    parent_run_id: str | None = None,
    tracking_uri: str | None = None,
    repo_root: Path | None = None,
) -> str:
    """Create, populate via batched API calls, and finish a single MLflow run."""
    mlflow = require_mlflow()
    from mlflow.entities import Metric, Param

    uri = configure_tracking(tracking_uri, repo_root=repo_root)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)

    run_tags: dict[str, str] = {}
    if tags:
        for key, value in tags.items():
            if value is not None:
                run_tags[str(key)] = stringify_tag(value)
    if parent_run_id:
        run_tags["mlflow.parentRunId"] = parent_run_id
    run_tags["mlflow.runName"] = run_name

    run = client.create_run(experiment_id=experiment_id, tags=run_tags, run_name=run_name)
    run_id = str(run.info.run_id)
    timestamp_ms = int(run.info.start_time)

    param_entities = [
        Param(str(key), stringify_param(value))
        for key, value in (params or {}).items()
        if value is not None
    ]
    metric_entities: list[Metric] = []
    for key, value in (metrics or {}).items():
        if is_finite_number(value):
            metric_entities.append(Metric(sanitize_metric_name(key), float(value), timestamp_ms, 0))
    for key, value, step in step_metrics or ():
        if is_finite_number(value):
            metric_entities.append(
                Metric(sanitize_metric_name(key), float(value), timestamp_ms, int(step))
            )

    # MLflow limits batch size (100 params, 1000 metrics per call).
    for start in range(0, len(param_entities), 100):
        client.log_batch(run_id=run_id, params=param_entities[start : start + 100])
    for start in range(0, len(metric_entities), 1000):
        client.log_batch(run_id=run_id, metrics=metric_entities[start : start + 1000])

    client.set_terminated(run_id, status="FINISHED")
    return run_id


def read_run_metrics(
    run_id: str,
    tracking_uri: str | None = None,
    repo_root: Path | None = None,
) -> dict[str, float]:
    """Fetch the logged summary metrics dictionary for one MLflow run."""
    mlflow = require_mlflow()
    uri = configure_tracking(tracking_uri, repo_root=repo_root)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    return {str(key): float(value) for key, value in run.data.metrics.items()}
