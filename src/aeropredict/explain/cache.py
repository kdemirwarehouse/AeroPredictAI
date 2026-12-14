"""Reuse unaggregated SHAP tensors when the explanation inputs and settings match."""

import hashlib
import json
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from aeropredict.explain.shap_values import (
    BACKGROUND_SIZE,
    GRADIENT_DRAWS,
    SEED,
    ShapValues,
)

CACHE_VERSION = 1
FIELDS = ("values", "baseline", "raw_prediction", "prediction")
KEYS = ["fold", "unit_id", "cycle", "true_rul"]


def digest_file(path: Path) -> str:
    """Fingerprint a trusted model artifact without storing its contents in the cache."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(
    keys: pd.DataFrame,
    dimensions: list[str],
    model_digest: str,
    inputs: NDArray,
    background: NDArray | None,
    background_keys: pd.DataFrame | None,
) -> tuple[str, dict, NDArray, NDArray]:
    points = keys[KEYS].to_numpy(dtype=np.int64)
    reference = (
        np.empty((0, 2), dtype=np.int64)
        if background_keys is None
        else background_keys[["unit_id", "cycle"]].to_numpy(dtype=np.int64)
    )
    meta = {
        "format": CACHE_VERSION,
        "dimensions": dimensions,
        "model_sha256": model_digest,
        "versions": {
            name: version(name)
            for name in ("shap", "numpy", "torch" if background is not None else "xgboost")
        },
        "seed": SEED,
        "background_size": BACKGROUND_SIZE if background is not None else None,
        "gradient_draws": GRADIENT_DRAWS if background is not None else None,
    }
    fingerprint = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for array in (points, inputs, reference, background):
        if array is not None:
            fingerprint.update(str((array.shape, array.dtype.str)).encode())
            fingerprint.update(np.ascontiguousarray(array).view(np.uint8))
    return fingerprint.hexdigest(), meta, points, reference


def _read_values(path: Path, token: str) -> ShapValues | None:
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if saved["fingerprint"].item() == token:
                return ShapValues(**{name: saved[name] for name in FIELDS})
    return None


def read_matching_values(
    path: Path,
    keys: pd.DataFrame,
    dimensions: list[str],
    model_digest: str,
    inputs: NDArray,
    *,
    background: NDArray | None = None,
    background_keys: pd.DataFrame | None = None,
) -> ShapValues | None:
    """Look up a prior batch without modifying it or recomputing attributions."""
    if not path.is_file():
        return None
    token, _, _, _ = _identity(keys, dimensions, model_digest, inputs, background, background_keys)
    return _read_values(path, token)


def cached_values(
    path: Path,
    keys: pd.DataFrame,
    dimensions: list[str],
    model_digest: str,
    inputs: NDArray,
    calculate: Callable[[], ShapValues],
    *,
    background: NDArray | None = None,
    background_keys: pd.DataFrame | None = None,
) -> tuple[ShapValues, bool]:
    """Return a matching cache entry or atomically publish a new one."""
    token, meta, points, reference = _identity(
        keys, dimensions, model_digest, inputs, background, background_keys
    )
    existing = _read_values(path, token)
    if existing is not None:
        return existing, True

    result = calculate()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez_compressed(
            temporary,
            fingerprint=token,
            metadata=json.dumps(meta, sort_keys=True),
            points=points,
            point_columns=np.asarray(KEYS),
            dimensions=np.asarray(dimensions),
            background_points=reference,
            background_point_columns=np.asarray(["unit_id", "cycle"]),
            **{name: getattr(result, name) for name in FIELDS},
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return result, False
