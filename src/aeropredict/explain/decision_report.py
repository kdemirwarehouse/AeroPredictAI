"""Write ADR 023 summaries and the registered bilingual cases."""

import json
from pathlib import Path

from aeropredict.config import DataConfig
from aeropredict.explain.decision_study import SUMMARY

CASE_TITLES = {
    "near_median_decision": (
        "Decision closest to the median lifetime",
        "Medyan ömre en yakın karar",
    ),
    "shortest_life": ("Shortest-lived engine", "En kısa ömürlü motor"),
    "warning_fallback": ("Warning fallback", "Uyarı sonrası sabit takvim"),
    "zero_fault": ("Injected zero-reading fault", "Yapay sıfır okuma arızası"),
}


def _format(value, spec):
    return format(value, spec) if value is not None else "Unavailable"


def summary_markdown(summary: dict) -> str:
    """Show the sample counts, comparison rates and omissions beside the results."""
    lines = [
        "# Maintenance decision explanations",
        "",
        "ADR 023 uses saved ADR 020 decisions, training histories and frozen predictors.",
        "",
        "| Subset and model | Explained | No decision | Failures | Low confidence | Seconds |",
        "| --- | ---: | --- | --- | ---: | ---: |",
    ]
    for label, row in summary["families"].items():
        absent = ", ".join(map(str, row["no_decision"])) or "None"
        failed = ", ".join(map(str, row["failures"])) or "None"
        lines.append(
            f"| {label} | {row['decisions_explained']} | {absent} | {failed} | "
            f"{row['low_confidence']} | {summary['seconds'][label]:.1f} |"
        )
    lines += [
        "",
        "Failure and no-decision lists cover the full simulated cohort for each completed model.",
        "",
        "## Consistency and local faithfulness",
        "",
    ]
    overlap = summary["gru_xgboost_overlap"]
    if overlap is not None:
        average = _format(overlap["mean"], ".3f")
        lines.append(
            f"- GRU–XGBoost top-driver Jaccard averaged {average} across "
            f"{overlap['evaluated']} paired engines ({overlap['excluded']} empty unions)."
        )
    for label, row in summary["families"].items():
        if "stability" in row:
            stability, test = row["stability"], row["counterfactual"]
            lines.append(
                f"- {label} three-cycle Jaccard averaged "
                f"{_format(stability['mean'], '.3f')} across {stability['evaluated']} engines "
                f"({stability['excluded']} excluded). Threshold crossing was delayed on "
                f"{test['targeted_delayed']}/{test['evaluated']} targeted interventions "
                f"({_format(test['targeted_rate'], '.2%')}) and "
                f"{test['random_delayed']}/{test['random_trials']} random interventions "
                f"({_format(test['random_rate'], '.2%')})."
            )
        if "shift_sensors" in row:
            shift = row["shift_sensors"]
            lines.append(
                f"- {label} showed an ADR 012 shift sensor in {shift['detected']}/"
                f"{shift['evaluated']} fallback explanations ({shift['rate']:.1%})."
            )
    lines += ["", "## Registered cases", ""]
    for case, row in summary["cases"].items():
        lines.append(f"### {CASE_TITLES[case][0]}")
        if row is None:
            lines += ["", "Unavailable.", ""]
        else:
            lines += ["", row["text"]["en"], "", row["text"]["tr"], ""]
    if summary["skipped"]:
        lines += ["## Skipped", ""]
        lines.extend(f"- {label} — {reason}." for label, reason in summary["skipped"].items())
        lines.append("")
    lines += [
        f"Total evaluation time was {summary['seconds']['total']:.1f} seconds.",
        "",
        "Healthy-mean replacement measures local model sensitivity. Intervention histories can "
        "fall outside the training distribution. M4 uses source calibration; FD003 coverage is "
        "uncertain under sensor shift. Simulated engines and one validation repeat limit "
        "generalization.",
        "",
    ]
    return "\n".join(lines)


def write_reports(data: DataConfig, summary: dict, cards: dict) -> list[Path]:
    """Persist summary JSON, summary Markdown, and a separate card per language and case."""
    summary = {**summary, "cases": cards}
    output = data.metrics_dir()
    card_dir = data.artifacts_dir / "reports" / "decision_cards"
    card_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = (output / f"{SUMMARY}.{extension}" for extension in ("json", "md"))
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    md_path.write_text(summary_markdown(summary), encoding="utf-8")
    paths = [json_path, md_path]
    for name, row in cards.items():
        for index, language in enumerate(("en", "tr")):
            missing = "Unavailable." if language == "en" else "Örnek mevcut değil."
            content = missing if row is None else row["text"][language]
            path = card_dir / f"{name}.{language}.md"
            path.write_text(f"# {CASE_TITLES[name][index]}\n\n{content}\n", encoding="utf-8")
            paths.append(path)
    return paths
