"""Acquire the checksum-verified C-MAPSS archive."""

import argparse
from pathlib import Path

from aeropredict.config import load_data_config
from aeropredict.data.ingestion import acquire_data
from aeropredict.utils.logger import configure_logging


def main() -> None:
    """Parse CLI arguments and acquire all four subsets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a manually downloaded ZIP")
    args = parser.parse_args()
    configure_logging()
    acquire_data(load_data_config(), args.archive)


if __name__ == "__main__":
    main()
