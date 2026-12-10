"""Download verified archives and read whitespace-delimited NASA source files."""

import hashlib
import io
import logging
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from aeropredict.config import DataConfig
from aeropredict.utils.logger import write_json

LOGGER = logging.getLogger(__name__)
SUBSETS = {"FD001": (100, 100), "FD002": (260, 259), "FD003": (100, 100), "FD004": (249, 248)}
KEYS = ("unit_id", "cycle")
SETTINGS = tuple(f"setting_{i}" for i in range(1, 4))
SENSORS = tuple(f"sensor_{i}" for i in range(1, 22))
COLUMNS = KEYS + SETTINGS + SENSORS
MEMBERS = {f"{split}_{subset}.txt" for split in ("train", "test", "RUL") for subset in SUBSETS}


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 checksum of a local file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def raw_paths(root: Path, subset: str) -> tuple[Path, Path, Path]:
    """Return the official train, test, and test endpoint label paths."""
    if subset not in SUBSETS:
        raise ValueError(f"Unknown C-MAPSS subset: {subset}")
    return tuple(root / f"{kind}_{subset}.txt" for kind in ("train", "test", "RUL"))


def _extract_verified(content: bytes, config: DataConfig, source: str) -> None:
    with ZipFile(io.BytesIO(content)) as archive:
        nested = [
            name for name in archive.namelist() if PurePosixPath(name).name == "CMAPSSData.zip"
        ]
        if nested:
            if len(nested) != 1:
                raise ValueError("Expected exactly one nested CMAPSSData.zip")
            content = archive.read(nested[0])
    checksum = hashlib.sha256(content).hexdigest()
    if checksum != config.archive_sha256:
        raise ValueError(f"C-MAPSS inner archive checksum mismatch: {checksum}")

    config.raw_dir.parent.mkdir(parents=True, exist_ok=True)
    if config.raw_dir.exists():
        raise FileExistsError(f"Raw destination already exists: {config.raw_dir}")
    with TemporaryDirectory(dir=config.raw_dir.parent) as staging:
        destination = Path(staging) / "cmapss"
        destination.mkdir()
        with ZipFile(io.BytesIO(content)) as archive:
            by_name = {
                PurePosixPath(name).name: name
                for name in archive.namelist()
                if PurePosixPath(name).name in MEMBERS
            }
            if by_name.keys() != MEMBERS:
                raise ValueError("Archive is missing expected C-MAPSS members")
            for name, member in sorted(by_name.items()):
                (destination / name).write_bytes(archive.read(member))
        write_json(
            destination / "provenance.json",
            {
                "source": source,
                "accessed_at_utc": datetime.now(UTC).isoformat(),
                "archive_sha256": checksum,
                "files": {name: sha256(destination / name) for name in sorted(MEMBERS)},
            },
        )
        destination.rename(config.raw_dir)


def acquire_data(config: DataConfig, archive_path: Path | None = None) -> None:
    """Acquire all subsets from a verified archive, preserving existing observations."""
    if config.raw_dir.exists():
        if all((config.raw_dir / name).is_file() for name in MEMBERS):
            LOGGER.info("Using existing complete raw dataset")
            return
        raise FileExistsError("Raw directory already exists with incomplete files; see README")
    if archive_path is not None:
        _extract_verified(archive_path.read_bytes(), config, f"local archive: {archive_path.name}")
        return
    for url in config.sources:
        try:
            with urlopen(url, timeout=30) as response:
                content = response.read()
            _extract_verified(content, config, url)
        except (URLError, TimeoutError, BadZipFile, ValueError) as exc:
            LOGGER.warning(
                "Archive source failed",
                extra={"details": {"host": urlsplit(url).hostname, "error": str(exc)}},
            )
        else:
            LOGGER.info("Verified and extracted all C-MAPSS subsets")
            return
    raise RuntimeError("C-MAPSS download failed. See the README for manual dataset placement.")


def _read_table(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See the README for dataset placement.")
    # Check every row because a parser can pad short rows or infer an index on long ones.
    with path.open(encoding="ascii") as stream:
        for line_number, line in enumerate(stream, start=1):
            fields = line.split()
            if len(fields) != len(columns):
                raise ValueError(f"{path.name}:{line_number}: expected {len(columns)} fields")
    frame = pd.read_csv(path, sep=r"\s+", header=None, dtype="float64")
    frame.columns = list(columns)
    return frame


def load_observations(path: Path) -> pd.DataFrame:
    """Load observations with integer identifiers and numeric sensor values."""
    frame = _read_table(path, COLUMNS)
    for key in KEYS:
        values = frame[key].to_numpy()
        if np.isfinite(values).all() and np.equal(values, np.floor(values)).all():
            frame[key] = frame[key].astype("int64")
    return frame


def load_terminal_labels(path: Path) -> pd.DataFrame:
    """Map the official line ordering to NASA's one-based test engine identifiers."""
    labels = _read_table(path, ("rul",))
    values = labels["rul"].to_numpy()
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or not (values == values.astype(int)).all()
    ):
        raise ValueError(f"{path.name}: labels must be finite nonnegative integers")
    labels.insert(0, "unit_id", np.arange(1, len(labels) + 1))
    return labels.astype("int64")
