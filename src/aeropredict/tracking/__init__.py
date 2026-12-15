"""Local MLflow experiment tracking and historical backfill (ADR 024).

All ``mlflow`` imports stay inside this package and are performed lazily so the
base ``aeropredict`` package and CI continue to run without ``mlflow`` installed.
"""

from aeropredict.tracking.mlflow_utils import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_DB_NAME,
    default_artifact_uri,
    default_tracking_uri,
    file_sha256,
    git_metadata,
    sanitize_metric_name,
)

__all__ = [
    "DEFAULT_ARTIFACT_DIR",
    "DEFAULT_DB_NAME",
    "default_artifact_uri",
    "default_tracking_uri",
    "file_sha256",
    "git_metadata",
    "sanitize_metric_name",
]
