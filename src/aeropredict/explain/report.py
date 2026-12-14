"""Summarize ADR 021 attributions, perturbations, transfer, and fault evidence."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from aeropredict.explain.experiment import Batch
from aeropredict.explain.faithfulness import deletion_summary, fold_agreement, rank_agreement
from aeropredict.explain.shap_values import TREE_TOLERANCE

BANDS = ("0–30", "30–80", "80–150")
SHIFTED = {"sensor_6", "sensor_7", "sensor_12", "sensor_15", "sensor_20", "sensor_21"}


def sensor_points(batch: Batch) -> pd.DataFrame:
    """Expose a long table of signed grouped attributions, one row per sensor and cutoff."""
    wide = pd.DataFrame(batch.grouped, columns=batch.sensors).assign(
        **{name: values.to_numpy() for name, values in batch.points.items()}
    )
    return (
        wide.assign(model=batch.model)
        .melt(id_vars=[*batch.points.columns, "model"], var_name="sensor", value_name="shap")
        .assign(abs_shap=lambda table: table["shap"].abs())
    )


def additivity(batches: list[Batch]) -> dict:
    """Summarize raw prediction minus SHAP reconstruction, in cycles."""
    gaps = np.abs(np.concatenate([batch.explanation.residual() for batch in batches]))
    return {
        "mean_abs": float(gaps.mean()),
        "p95_abs": float(np.quantile(gaps, 0.95)),
        "max_abs": float(gaps.max()),
        "within_tree_tolerance": bool(gaps.max() <= TREE_TOLERANCE)
        if batches[0].model == "xgboost"
        else None,
    }


def fault_points(
    clean: Batch, faulty: Batch, eligible: np.ndarray, index: int, fault: str
) -> pd.DataFrame:
    """Compare the injected sensor's contribution to the same clean cutoff."""
    before, after = np.abs(clean.grouped[eligible]), np.abs(faulty.grouped)

    def share(values):
        total = values.sum(axis=1)
        return 100 * np.divide(values[:, index], total, out=np.zeros(len(total)), where=total > 0)

    return faulty.points.assign(
        fault=fault,
        sensor=faulty.sensors[index],
        clean_share=share(before),
        faulty_share=share(after),
        clean_top1=(before.argmax(axis=1) == index) & (before[:, index] > 0),
        faulty_top1=(after.argmax(axis=1) == index) & (after[:, index] > 0),
    ).assign(share_change=lambda table: table["faulty_share"] - table["clean_share"])


def transfer_importance(batches: list[Batch], clusters: pd.DataFrame) -> pd.DataFrame:
    """Report importance by inferred cluster and signed contributions close to failure."""
    records = []
    for batch in batches:
        points = batch.points.assign(prediction=batch.explanation.prediction)
        matched = points.merge(
            clusters[["unit_id", "cluster"]], on="unit_id", how="left", validate="many_to_one"
        )
        if set(matched["cluster"]) != {"A", "B"}:
            raise ValueError("ADR 012 cluster labels must cover all FD003 cutoffs")
        for cluster in ("A", "B"):
            inside = matched["cluster"].eq(cluster).to_numpy()
            late = inside & matched["true_rul"].lt(30).to_numpy()
            bias = (matched.loc[late, "prediction"] - matched.loc[late, "true_rul"]).mean()
            for index, sensor in enumerate(batch.sensors):
                records.append(
                    {
                        "model": batch.model,
                        "cluster": cluster,
                        "sensor": sensor,
                        "points": int(inside.sum()),
                        "near_failure_points": int(late.sum()),
                        "mean_abs_shap": np.abs(batch.grouped[inside, index]).mean(),
                        "near_failure_mean_signed_shap": batch.grouped[late, index].mean(),
                        "near_failure_bias": bias,
                        "adr012_shifted": sensor in SHIFTED,
                    }
                )
    result = pd.DataFrame.from_records(records)
    signed = result.pivot(
        index=["model", "sensor"], columns="cluster", values="near_failure_mean_signed_shap"
    )
    return result.join(
        (signed["B"] - signed["A"]).rename("near_failure_b_minus_a"), on=["model", "sensor"]
    )


def _records(table: pd.DataFrame) -> list[dict]:
    return json.loads(table.to_json(orient="records", double_precision=12))


def summarize(batches: list[Batch], metrics: Path, permutation: Path, result: dict) -> None:
    """Write clean attribution and faithfulness CSVs and collect their report statistics."""
    rows = pd.concat([sensor_points(batch) for batch in batches], ignore_index=True)
    rows.to_csv(metrics / "shap_sensor_points.csv", index=False)
    overall = rows.groupby(["model", "sensor"], as_index=False)["abs_shap"].mean()
    overall = overall.rename(columns={"abs_shap": "mean_abs_shap"}).sort_values(
        ["model", "mean_abs_shap", "sensor"], ascending=[True, False, True]
    )
    overall.to_csv(metrics / "shap_global.csv", index=False)
    result["global_importance"] = _records(overall)
    bands = rows.assign(band=pd.cut(rows["true_rul"], [0, 30, 80, 151], right=False, labels=BANDS))
    band_table = bands.groupby(["model", "band", "sensor"], observed=True, as_index=False).agg(
        mean_abs_shap=("abs_shap", "mean"), points=("shap", "size")
    )
    band_table.to_csv(metrics / "shap_bands.csv", index=False)
    result["band_importance"] = _records(band_table)

    ranks = rows.groupby(["model", "fold", "sensor"])["abs_shap"].mean().unstack("sensor")
    pairs = pd.concat(
        [
            fold_agreement(ranks.loc[model]).assign(model=model)
            for model in overall["model"].unique()
        ],
        ignore_index=True,
    )
    pairs.to_csv(metrics / "shap_fold_agreement.csv", index=False)
    result["fold_spearman"] = pairs.groupby("model")["spearman"].mean().to_dict()

    perturbations = []
    for batch in batches:
        sample = batch.points.iloc[batch.deletion["point"]].reset_index(drop=True)
        perturbations.append(
            pd.concat([sample, batch.deletion.drop(columns="point")], axis=1).assign(
                model=batch.model
            )
        )
    per_point = pd.concat(perturbations, ignore_index=True)
    per_point.to_csv(metrics / "shap_deletion_points.csv", index=False)
    deletion = deletion_summary(per_point)
    deletion.to_csv(metrics / "shap_deletion.csv", index=False)
    result["deletion"] = _records(deletion)
    result["points"] = {
        model: int(group[["fold", "unit_id", "cycle"]].drop_duplicates().shape[0])
        for model, group in rows.groupby("model")
    }
    result["additivity"] = {
        model: additivity([batch for batch in batches if batch.model == model])
        for model in overall["model"].unique()
    }
    tree = [batch for batch in batches if batch.model == "xgboost"]
    if tree:
        non_sensor = np.concatenate(
            [batch.explanation.values.sum(axis=1) - batch.grouped.sum(axis=1) for batch in tree]
        )
        result["xgboost_non_sensor_mean_abs_shap"] = float(np.abs(non_sensor).mean())

    gru = [batch for batch in batches if batch.model == "gru"]
    if gru:
        signed = np.concatenate([batch.explanation.values for batch in gru])
        values = np.abs(signed)
        profile = pd.DataFrame(
            {
                "step": np.arange(values.shape[1]) + 1,
                "mean_abs_shap": values.mean(axis=(0, 2)),
                "mean_signed_step_shap": signed.sum(axis=2).mean(axis=0),
            }
        )
        profile.to_csv(metrics / "shap_time.csv", index=False)
        result["last_five_share"] = float(values[:, -5:, :].sum() / values.sum())
        if permutation.is_file():
            prior = pd.DataFrame(
                json.loads(permutation.read_text(encoding="utf-8"))["importance"]
            ).set_index("sensor")
            current = overall[overall["model"] == "gru"].set_index("sensor")
            result["permutation_spearman"] = rank_agreement(
                current["mean_abs_shap"], prior["rmse_increase"]
            )
        else:
            result["skipped"]["permutation"] = f"{permutation.name} is missing"


def summarize_faults(frames: list[pd.DataFrame], metrics: Path, result: dict) -> None:
    """Save paired per-point fault results and per-sensor averages."""
    paired = pd.concat(frames, ignore_index=True)
    paired.to_csv(metrics / "shap_fault_points.csv", index=False)
    average = paired.groupby(["fault", "sensor"], as_index=False).agg(
        points=("cycle", "size"),
        clean_share=("clean_share", "mean"),
        faulty_share=("faulty_share", "mean"),
        share_change=("share_change", "mean"),
        clean_top1=("clean_top1", "mean"),
        faulty_top1=("faulty_top1", "mean"),
    )
    average.to_csv(metrics / "shap_faults.csv", index=False)
    result["faults"] = _records(average)


def summarize_transfer(
    batches: list[Batch], clusters: pd.DataFrame, metrics: Path, result: dict
) -> None:
    """Save FD003 attribution results and identify the largest positive cluster gaps."""
    table = transfer_importance(batches, clusters)
    metrics.mkdir(parents=True, exist_ok=True)
    table.to_csv(metrics / "shap_transfer.csv", index=False)
    result["transfer"] = {}
    for model, group in table.groupby("model"):
        gaps = group[group["cluster"] == "B"].sort_values("near_failure_b_minus_a", ascending=False)
        leading = gaps[gaps["near_failure_b_minus_a"] > 0].head(5)
        metrics_by_cluster = group.drop_duplicates("cluster").set_index("cluster")
        result["transfer"][model] = {
            "clusters": metrics_by_cluster[
                ["points", "near_failure_points", "near_failure_bias"]
            ].to_dict(orient="index"),
            "leading_positive_gaps": _records(
                leading[["sensor", "near_failure_b_minus_a", "adr012_shifted"]]
            ),
            "additivity": additivity([batch for batch in batches if batch.model == model]),
        }


def markdown(result: dict) -> str:
    """Format attribution findings for the local research report."""
    lines = [
        "# ADR 021 SHAP results",
        "",
        "FD001 and FD003 training histories only. All model weights were loaded from prior runs.",
        "",
        "## FD001 global importance (mean absolute grouped SHAP in cycles)",
        "",
    ]
    overall = pd.DataFrame(result["global_importance"])
    pivot = overall.pivot(index="sensor", columns="model", values="mean_abs_shap")
    pivot = pivot.reindex(sorted(pivot.index, key=lambda name: int(name.split("_")[-1])))
    lines += [
        "| Sensor | XGBoost | GRU |",
        "| --- | ---: | ---: |",
        *[
            f"| {name} | {row.get('xgboost', float('nan')):.3f} | {row.get('gru', float('nan')):.3f} |"
            for name, row in pivot.iterrows()
        ],
        "",
        "## Reliability",
        "",
        "| Model | k | SHAP change | Random change | Gap [95% engine CI] |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in result["deletion"]:
        lines.append(
            f"| {row['model']} | {row['k']} | {row['shap_change']:.2f} | {row['random_change']:.2f} "
            f"| {row['delta']:+.2f} [{row['ci_low']:+.2f}, {row['ci_high']:+.2f}] |"
        )
    lines += ["", "Absolute additivity residuals are in cycles (mean / p95 / max).", ""]
    for model, stats in result["additivity"].items():
        lines.append(
            f"- {model} residuals were {stats['mean_abs']:.5f} / {stats['p95_abs']:.5f} / "
            f"{stats['max_abs']:.5f}. Fold rank Spearman was {result['fold_spearman'][model]:.3f}."
        )
    if "permutation_spearman" in result:
        lines.append(
            f"- The GRU rank had a Spearman correlation of {result['permutation_spearman']:.3f} "
            "with ADR 018 permutation importance."
        )
    if "last_five_share" in result:
        lines.append(
            f"- The last five GRU steps accounted for {result['last_five_share']:.1%} "
            "of absolute cell attribution."
        )
    if "xgboost_non_sensor_mean_abs_shap" in result:
        lines.append(
            "- The XGBoost cycle and settings together accounted for "
            f"{result['xgboost_non_sensor_mean_abs_shap']:.2f} mean absolute SHAP cycles."
        )
    lines += ["", "## Leading sensors by true RUL band", ""]
    bands = pd.DataFrame(result["band_importance"])
    for (model, band), group in bands.groupby(["model", "band"], sort=False):
        top = group.nlargest(3, "mean_abs_shap")
        leaders = ", ".join(
            f"{row.sensor} ({row.mean_abs_shap:.2f})" for row in top.itertuples(index=False)
        )
        lines.append(
            f"- For {model} at {band} cycles ({int(group['points'].max())} points), "
            f"the leading sensors were {leaders}."
        )
    if result.get("transfer"):
        lines += ["", "## FD003 transfer", ""]
        for model, stats in result["transfer"].items():
            for cluster, metrics in stats["clusters"].items():
                lines.append(
                    f"- In cluster {cluster}, {model} had a near-failure bias of "
                    f"{metrics['near_failure_bias']:+.2f} cycles ({metrics['near_failure_points']} points)."
                )
            gaps = ", ".join(
                f"{row['sensor']} ({row['near_failure_b_minus_a']:+.2f})"
                for row in stats["leading_positive_gaps"]
            )
            lines.append(
                f"- For {model}, the largest positive B-minus-A signed contributions came from "
                f"{gaps}, in cycles."
            )
    if result.get("faults"):
        lines += ["", "## Single-sensor faults", ""]
        for fault, group in pd.DataFrame(result["faults"]).groupby("fault"):
            lines.append(
                f"- The {fault} fault changed the injected sensor's mean share by "
                f"{group['share_change'].mean():+.1f} percentage points. Its attribution ranked "
                f"first in {group['faulty_top1'].mean():.1%} of instances "
                f"({group['clean_top1'].mean():.1%} on matched clean inputs)."
            )
    lines += ["", "## Runs and limits", ""]
    for name, seconds in result["timings"].items():
        lines.append(f"- {name} took {seconds:.1f} s.")
    lines.extend(f"- Skipped {name} ({reason})." for name, reason in result["skipped"].items())
    lines += [
        "",
        "Correlated inputs and the choice of reference can alter the rankings. Replacing feature "
        "groups by fitting means may create unusual combinations. FD003 clusters are retrospective. "
        "These contributions describe the models' responses to their inputs and reference values.",
    ]
    return "\n".join(lines) + "\n"
