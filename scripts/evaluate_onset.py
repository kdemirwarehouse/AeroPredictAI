"""ADR 019: engine-specific RUL caps from degradation onset (pre-analysis and comparison)."""

from aeropredict.config import dataset_parser, load_data_config, load_training_config
from aeropredict.evaluation.onset_report import render_preanalysis, run_preanalysis
from aeropredict.utils.logger import configure_logging


def main() -> None:
    """Run one stage. ``caps`` trains no RUL model; ``report`` reads saved CV predictions."""
    parser = dataset_parser(__doc__)
    parser.add_argument("--stage", choices=("caps", "report"), default="caps")
    args = parser.parse_args()
    data = load_data_config(args.subset)
    config = load_training_config()
    configure_logging(data.metrics_dir() / "onset.jsonl")
    if args.stage == "caps":
        payload = run_preanalysis(data, config)
        print(
            render_preanalysis(payload["summary"], payload["seconds"])
            .encode("ascii", "replace")
            .decode()
        )
        return
    from aeropredict.evaluation.onset_report import run_report

    print(run_report(data, config).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
