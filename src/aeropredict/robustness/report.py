"""Markdown report of the ADR 018 sensor fault experiment."""

import pandas as pd

from aeropredict.robustness.faults import FAULT_LABELS


def md_table(headers: list[str], body: list[list[str]]) -> str:
    """Render a GitHub Markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def pct(value: float) -> str:
    """Format a share as a percentage with one decimal."""
    return f"{100 * value:.1f}%"


def heat_table(rows: pd.DataFrame, model: str, column: str, fmt: str, as_pct: bool) -> str:
    """Sensor (and pair) × fault table of one column for one model."""
    part = rows[rows["model"] == model]
    pivot = part.pivot(index="sensors", columns="fault", values=column)
    order = list(dict.fromkeys(part["sensors"]))
    faults = [f for f in FAULT_LABELS if f in pivot.columns]
    body = []
    for sensors in order:
        cells = [pct(v) if as_pct else format(v, fmt) for v in pivot.loc[sensors, faults]]
        body.append([sensors, *cells])
    return md_table(["Sensors", *[FAULT_LABELS[f] for f in faults]], body)


def markdown_report(summary: dict, rows: pd.DataFrame) -> str:
    """Build ``sensor_faults.md`` from the summary and the scenario table."""
    models = summary["models"]
    main = "gru" if "gru" in models else models[0]
    out = [
        "# Sensor fault robustness (ADR 018)",
        "",
        f"Models: {', '.join(models)}. Skipped: {summary['skipped_models'] or 'none'}. "
        f"Points: {summary['points']}. Pairs: {summary['pairs']}. Official test: not opened.",
        "",
        "## Reproduction of the fold models",
        "",
        md_table(
            ["Model", "Max abs difference vs cv_predictions (cycles)", "Exact (≤ 0.05)"],
            [
                [
                    m,
                    f"{summary['reproduction_max_abs_diff'][m]:.2e}",
                    str(summary["reproduction_exact"][m]),
                ]
                for m in models
            ],
        ),
        "",
        "## Clean reference (scored points)",
        "",
        md_table(
            ["Model", "RMSE", "Bias", "M4 90% coverage", "Dangerous side", "Width"],
            [
                [
                    m,
                    f"{v['rmse']:.2f}",
                    f"{v['bias']:+.2f}",
                    pct(v["coverage"]),
                    pct(v["danger"]),
                    f"{v['width']:.1f}",
                ]
                for m, v in summary["clean"]["models"].items()
            ],
        ),
        "",
        "False-alarm rate on clean windows: "
        + ", ".join(f"{k} {pct(v)}" for k, v in summary["clean"]["false_alarm"].items())
        + ".",
        "",
        f"## Sensitivity map ({main}): RMSE increase (cycles)",
        "",
        heat_table(rows, main, "rmse_increase", ".1f", False),
        "",
        f"## {main}: bias shift (cycles, positive = later = dangerous)",
        "",
        heat_table(rows, main, "bias_shift", "+.1f", False),
        "",
        "## Warning rate of the union of Isolation Forest and autoencoder",
        "",
        heat_table(rows, main, "warn_any", "", True),
        "",
        "## Mean effect per model and fault (single sensors)",
        "",
        md_table(
            [
                "Model",
                "Fault",
                "Mean RMSE +",
                "Worst RMSE + (sensor)",
                "Mean bias shift",
                "Cells ≥ +10",
            ],
            [
                [
                    m,
                    FAULT_LABELS[f],
                    f"{v['rmse_increase_mean']:.1f}",
                    f"{v['rmse_increase_max']:.1f} ({v['rmse_increase_max_sensor']})",
                    f"{v['bias_shift_mean']:+.1f}",
                    str(v["cells_late_10"]),
                ]
                for m, faults in summary["sensitivity"].items()
                for f, v in faults.items()
            ],
        ),
        "",
        "## Detection rates by fault (mean over single sensors)",
        "",
        md_table(
            [
                "Fault",
                "IF",
                "AE",
                "IF or AE",
                "Rules",
                "All three",
                "Repeat",
                "Zero",
                "Range",
                "Pairs: IF or AE",
            ],
            [
                [
                    FAULT_LABELS[f],
                    pct(v["single"]["warn_if"]),
                    pct(v["single"]["warn_ae"]),
                    pct(v["single"]["warn_any"]),
                    pct(v["single"]["warn_rules"]),
                    pct(v["single"]["warn_any_rules"]),
                    pct(v["single"]["warn_rule_repeat"]),
                    pct(v["single"]["warn_rule_zero"]),
                    pct(v["single"]["warn_rule_range"]),
                    pct(v["pair"]["warn_any"]),
                ]
                for f, v in summary["detection"].items()
            ],
        ),
        "",
        "Rules versus detectors (share of faulty windows, single sensors):",
        "",
        md_table(
            ["Fault", "Both", "Detectors only", "Rules only", "Neither"],
            [
                [
                    FAULT_LABELS[f],
                    *[
                        pct(v["rules_vs_detectors"][k])
                        for k in ("both", "detectors_only", "rules_only", "neither")
                    ],
                ]
                for f, v in summary["detection"].items()
            ],
        ),
        "",
        "## Silent dangerous faults (bias shift ≥ +10 cycles, warning rate < 50%)",
        "",
    ]
    for name, label in (
        ("silent_dangerous", "IF or AE"),
        ("silent_dangerous_if", "Isolation Forest alone"),
        ("silent_dangerous_ae", "Autoencoder alone"),
        ("silent_after_rules", "IF or AE or rules"),
    ):
        block = summary["silent"][name]
        out.append(
            f"- **{label}**: {block['count']} of {block['late_cells']} late cells; "
            f"by model {block['by_model']}, by fault {block['by_fault']}."
        )
    items = summary["silent"]["silent_dangerous"]["items"]
    out += [
        "",
        md_table(
            [
                "Model",
                "Fault",
                "Sensors",
                "Bias shift [95% CI]",
                "RMSE +",
                "IF",
                "AE",
                "IF or AE",
                "Rules",
            ],
            [
                [
                    i["model"],
                    FAULT_LABELS[i["fault"]],
                    i["sensors"],
                    f"{i['bias_shift']:+.1f} [{i['bias_shift_lo']:+.1f}, {i['bias_shift_hi']:+.1f}]",
                    f"{i['rmse_increase']:.1f}",
                    pct(i["warn_if"]),
                    pct(i["warn_ae"]),
                    pct(i["warn_any"]),
                    pct(i["warn_rules"]),
                ]
                for i in items
            ],
        ),
        "",
        "## Timings (s)",
        "",
        f"`{summary.get('timings')}`",
        "",
    ]
    return "\n".join(out)
