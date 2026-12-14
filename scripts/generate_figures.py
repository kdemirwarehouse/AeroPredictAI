"""Regenerate exploratory and baseline figures from local data and results."""

from aeropredict.config import dataset_parser, load_data_config, load_training_config
from aeropredict.evaluation.anomaly_figures import generate_anomaly_figures
from aeropredict.evaluation.benchmark_figures import generate_benchmark_figures
from aeropredict.evaluation.conformal_figures import generate_conformal_figures
from aeropredict.evaluation.diagnostics import generate_evaluation_figures
from aeropredict.evaluation.exploration import generate_eda
from aeropredict.evaluation.final_figures import generate_final_figures
from aeropredict.evaluation.transfer_figures import generate_transfer_figures


def main() -> None:
    """Create all figure sets, or run one stage independently."""
    parser = dataset_parser(__doc__)
    parser.add_argument(
        "--stage",
        choices=(
            "all",
            "eda",
            "evaluation",
            "benchmark",
            "final",
            "conformal",
            "transfer",
            "zeroshot",
            "anomaly",
            "faults",
            "onset",
            "maintenance",
            "shap",
            "decision_explanations",
            "cost_ranking",
        ),
        default="all",
    )
    args = parser.parse_args()
    data = load_data_config(args.subset)
    if args.stage in ("eda", "all"):
        generate_eda(data, load_training_config())
    if args.stage in ("evaluation", "all"):
        generate_evaluation_figures(data)
    if args.stage in ("benchmark", "all"):
        generate_benchmark_figures(data)
    if args.stage == "final" or (
        args.stage == "all" and (data.metrics_dir() / "day2_official_test_metrics.csv").exists()
    ):
        generate_final_figures(data)
    if args.stage == "conformal" or (
        args.stage == "all" and (data.metrics_dir() / "conformal_cv.json").exists()
    ):
        generate_conformal_figures(data)
    if args.stage == "transfer":
        generate_transfer_figures(data)
    if args.stage == "anomaly":
        print(*generate_anomaly_figures(data), sep="\n")
    if args.stage == "faults":
        from aeropredict.robustness.figures import generate_fault_figures

        print(*generate_fault_figures(data), sep="\n")
    if args.stage == "maintenance":
        from aeropredict.maintenance.figures import generate_maintenance_figures

        print(*generate_maintenance_figures(data), sep="\n")
    if args.stage == "cost_ranking":
        from aeropredict.maintenance.cost_figures import generate_cost_figures

        if args.subset != "FD001":
            parser.error("the cost-ranking figure stage uses FD001")
        print(*generate_cost_figures(data), sep="\n")
    if args.stage == "shap":
        from aeropredict.explain.figures import generate_shap_figures

        if args.subset != "FD001":
            parser.error("the SHAP figure stage uses FD001 and its saved FD003 transfer tables")
        print(*generate_shap_figures(data), sep="\n")
    if args.stage == "decision_explanations":
        from aeropredict.explain.decision_figures import generate_decision_figures

        if data.subset != "FD001":
            parser.error("the decision-explanations figure stage uses the FD001 study summary")
        print(*generate_decision_figures(data), sep="\n")
    if args.stage == "onset":
        from aeropredict.evaluation.onset_figures import generate_onset_figures

        print(*generate_onset_figures(data), sep="\n")
    if args.stage == "zeroshot":
        # Needs the optional foundation-model environment (.venv-fm); imported only here.
        from aeropredict.zeroshot.figures import generate_zeroshot_figures

        generate_zeroshot_figures(data, load_training_config())


if __name__ == "__main__":
    main()
