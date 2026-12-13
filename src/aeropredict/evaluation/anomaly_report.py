"""Markdown summaries of the ADR 017 results (no computation)."""


def _pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def _num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def health_markdown(report: dict) -> str:
    """Render the health-score report (``anomaly_health.json``) as a Markdown table."""
    lines = [
        "# Health score (ADR 017, use 1)",
        "",
        f"Protocol: {report['protocol']}. Fit on cycles 1 to 30 of the fitting engines only.",
        "",
        "| Detector | Spearman vs RUL (pooled) | per fold | Spearman vs RUL cap 125 | "
        "Monotonicity mean / median | Alarmed engines | Lead time first alarm (median, alarmed) | "
        "Sustained alarm lead (median) | First alarm at RUL>125 | False alarm (cutoffs) | "
        "False alarm (all cycles) | Alarm in cycles 1-30 | Fit s/fold |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, d in report["detectors"].items():
        t = d["trajectory"]
        fits = [f["fit_seconds"] for f in d["folds"]]
        lines.append(
            f"| {name} | {_num(d['spearman_rul_pooled'])} | "
            f"{_num(d['spearman_rul_per_fold_mean'])} ± {_num(d['spearman_rul_per_fold_std'])} | "
            f"{_num(d['spearman_capped_rul_pooled'])} | "
            f"{_num(t['monotonicity_mean'])} / {_num(t['monotonicity_median'])} | "
            f"{_pct(t['alarmed_share'])} | {_num(t['lead_time_median_alarmed'], 0)} | "
            f"{_num(t['sustained_lead_time_median'], 0)} ({_pct(t['sustained_alarmed_share'], 0)}) | "
            f"{_pct(t['first_alarm_false_share'])} | {_pct(d['false_alarm_cutoffs'])} "
            f"(n={d['false_alarm_cutoffs_points']}) | {_pct(d['false_alarm_trajectory'])} | "
            f"{_pct(d['alarm_rate_first_30_cycles'])} | {sum(fits) / len(fits):.1f} |"
        )
    lines += [
        "",
        "Spearman is between the health score and the true RUL, so a good score is negative. "
        "Lead time is the true RUL at the first alarm of the whole trajectory. Sustained alarm "
        "means 5 consecutive alarm cycles. Cutoff-based numbers use the 5 protocol cutoffs per "
        "engine; trajectory numbers use every cycle of the 100 validation engines.",
    ]
    return "\n".join(lines) + "\n"


def _rate(cell: dict) -> str:
    if cell["rate"] is None:
        return "n/a"
    low, high = cell["ci"]
    return f"{_pct(cell['rate'])} [{_pct(low)}, {_pct(high)}]"


def _group(cell: dict) -> str:
    if not cell.get("points"):
        return "0 points"
    return (
        f"{cell['points']} ({_pct(cell['share'], 0)}) · RMSE {_num(cell['rmse'], 1)} "
        f"[{_num(cell['rmse_ci'][0], 1)}, {_num(cell['rmse_ci'][1], 1)}] · bias "
        f"{cell['bias']:+.1f} · cover {_pct(cell['coverage_90'])} · below {_pct(cell['below_lower_90'])}"
    )


def ood_markdown(report: dict) -> str:
    """Render the OOD report (``anomaly_ood.json``) as Markdown tables."""
    detectors = list(report["detectors"])
    lines = ["# Out-of-distribution warning (ADR 017, use 2)", ""]
    lines += [
        "Warning rate at the protocol cutoffs, 95% engine-bootstrap interval in brackets.",
        "",
        "| Scenario | Detector | Points | All cutoffs | True RUL ≤ 150 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for scenario, entry in report["scenarios"].items():
        for name in detectors:
            cell = entry[name]
            lines.append(
                f"| {scenario} | {name} | {cell['all']['points']} | {_rate(cell['all'])} | "
                f"{_rate(cell['le150'])} |"
            )
    lines += ["", "Warning rate by true-RUL band (all cutoffs):", ""]
    lines += [
        "| Scenario | Detector | 0-30 | 30-80 | 80-150 | 150+ |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for scenario, entry in report["scenarios"].items():
        for name in detectors:
            bands = entry[name]["bands"]
            lines.append(
                f"| {scenario} | {name} | "
                + " | ".join(_pct(bands[b]["rate"]) for b in ("0-30", "30-80", "80-150", "150+"))
                + " |"
            )
    question = report["main_question"]
    lines += [
        "",
        f"## Does the warning foresee a large GRU error on FD003? (true RUL ≤ 150, "
        f"{question['points']} points, M4 {int(100 * question['level'])}% interval)",
        "",
        "| Detector | Group | Points (share) · RMSE [95% CI] · bias · coverage · below lower bound |",
        "| --- | --- | --- |",
    ]
    for name in detectors:
        entry = question[name]
        for label in ("all", "warned", "unwarned"):
            lines.append(f"| {name} | {label} | {_group(entry[label])} |")
        selective = entry["selective"]
        lines.append(
            f"| {name} | selective | gives up {_pct(selective['given_up_share'])}; "
            f"RMSE {_num(selective['rmse_kept'], 1)} (random drop {_num(selective['random_drop_rmse_mean'], 1)}), "
            f"coverage {_pct(selective['coverage_90_kept'])} "
            f"(random drop {_pct(selective['random_drop_coverage_90_mean'])}) |"
        )
    lines += ["", "Per inferred cluster (ADR 012):", ""]
    lines += [
        "| Detector | Cluster | Group | Points · RMSE · bias · coverage |",
        "| --- | --- | --- | --- |",
    ]
    for name in detectors:
        for cluster, entry in question[name]["by_cluster"].items():
            for label in ("warned", "unwarned"):
                lines.append(f"| {name} | {cluster} | {label} | {_group(entry[label])} |")
    lines += ["", "Spearman correlation of the raw score with the GRU error:", ""]
    lines += ["| Detector | with signed error | with absolute error |", "| --- | ---: | ---: |"]
    for name in detectors:
        lines.append(
            f"| {name} | {_num(question[name]['spearman_score_vs_error'])} | "
            f"{_num(question[name]['spearman_score_vs_abs_error'])} |"
        )
    return "\n".join(lines) + "\n"
