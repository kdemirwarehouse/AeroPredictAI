"""Diagnose why the 1D-CNN trails the other deep models (ADR 009). Uses training engines only.

Runs small checks on one CV fold (default repeat 0, fold 0) and reads the saved CV tables. The
official NASA test files are never opened. Writes ``cnn_diagnosis.json`` to the metrics folder.
"""

import copy
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aeropredict.config import dataset_parser, load_data_config, load_training_config
from aeropredict.data.ingestion import load_observations, raw_paths
from aeropredict.data.preprocessing import add_training_rul
from aeropredict.deep.training import DeepRegressor
from aeropredict.evaluation.cross_validation import protocol_folds


def padding_rates(model: DeepRegressor, fold) -> dict[str, float]:
    """Share of windows with any padding, and of padded steps, in each data split."""
    builder, config = model.builder_, model.config
    stride = config.deep.train_window_stride
    train_ids = np.setdiff1d(fold.fitting["unit_id"].unique(), model.early_stopping_engines_)
    out = {}
    splits = {
        "training": (fold.fitting.loc[fold.fitting["unit_id"].isin(train_ids)], stride),
        "early_stopping": (
            fold.fitting.loc[fold.fitting["unit_id"].isin(model.early_stopping_engines_)],
            1,
        ),
    }
    for name, (frame, step) in splits.items():
        _, mask = builder.transform(frame)
        if step > 1:
            mask = mask[
                ((frame.sort_values(["unit_id", "cycle"])["cycle"] - 1) % step == 0).to_numpy()
            ]
        out[name] = {
            "windows": int(len(mask)),
            "windows_with_padding": float((~mask).any(axis=1).mean()),
            "padded_steps": float((~mask).mean()),
        }
    _, mask = builder.transform(fold.validation, fold.endpoints.index)
    out["validation_cutoffs"] = {
        "windows": int(len(mask)),
        "windows_with_padding": float((~mask).any(axis=1).mean()),
        "padded_steps": float((~mask).mean()),
    }
    return out


def conv_input_shape(model: DeepRegressor, windows, mask) -> list[int]:
    """Shape of the tensor that reaches the first Conv1d layer."""
    seen: list[list[int]] = []
    conv = model.network_.blocks[0][0]
    handle = conv.register_forward_hook(lambda _m, inputs, _o: seen.append(list(inputs[0].shape)))
    with torch.no_grad():
        model.network_(windows, mask)
    handle.remove()
    return seen[0]


def train_eval_gap(model: DeepRegressor, windows, mask, cap: float) -> dict[str, float]:
    """Compare eval-mode output with train-mode outputs on the same batch (cycles).

    Train-mode passes update BatchNorm running statistics, so they run on copies of the network.
    """
    net = model.network_.eval()
    with torch.no_grad():
        base, again = net(windows, mask), net(windows, mask)
        full = copy.deepcopy(net).train()(windows, mask)  # batch statistics and dropout
        batch_stats = copy.deepcopy(net)
        for module in batch_stats.modules():  # BatchNorm batch statistics only, dropout off
            if isinstance(module, torch.nn.BatchNorm1d):
                module.train()
        bn_only = batch_stats(windows, mask)
    return {
        "eval_vs_train_mode_mean_abs_cycles": float((base - full).abs().mean() * cap),
        "eval_vs_batchnorm_batch_stats_mean_abs_cycles": float((base - bn_only).abs().mean() * cap),
        "eval_repeat_max_abs_cycles": float((base - again).abs().max() * cap),
    }


def padding_value_sensitivity(model: DeepRegressor, windows, mask, cap: float) -> float:
    """Largest output change when padded values are overwritten with large random numbers."""
    changed = windows.clone()
    noise = torch.randn_like(changed) * 50.0
    changed[~mask] = noise[~mask]
    model.network_.eval()
    with torch.no_grad():
        delta = (model.network_(windows, mask) - model.network_(changed, mask)).abs().max()
    return float(delta * cap)


def batchnorm_padding_effect(model: DeepRegressor, windows, mask) -> list[dict[str, float]]:
    """Compare BatchNorm statistics over all steps with those over real steps only.

    Layer outputs are taken before BatchNorm on a batch of training windows. The ``padded_share``
    is the fraction of positions that padding occupies in that batch.
    """
    net, keep = model.network_, mask[:, None, :].float()
    rows, hidden = [], windows.transpose(1, 2) * keep
    with torch.no_grad():
        for index, block in enumerate(net.blocks):
            pre = block[1](block[0](hidden))
            real = pre.transpose(1, 2)[mask]  # (n_real_steps, channels)
            everything = pre.transpose(1, 2).reshape(-1, pre.shape[1])
            rows.append(
                {
                    "layer": index,
                    "padded_share": float(1 - mask.float().mean()),
                    "mean_shift_over_std": float(
                        ((everything.mean(0) - real.mean(0)) / real.std(0).clamp(min=1e-6))
                        .abs()
                        .mean()
                    ),
                    "variance_ratio_all_over_real": float(
                        (everything.var(0) / real.var(0).clamp(min=1e-12)).mean()
                    ),
                    "running_mean_vs_real_mean_over_std": float(
                        ((block[2].running_mean - real.mean(0)) / real.std(0).clamp(min=1e-6))
                        .abs()
                        .mean()
                    ),
                }
            )
            hidden = block[2](pre) * keep
    return rows


def fit_summary(model: DeepRegressor, fold, cap: float) -> dict[str, float]:
    """Training-set and early-stopping RMSE in cycles (eval mode), plus validation-curve shape."""
    train_ids = np.setdiff1d(fold.fitting["unit_id"].unique(), model.early_stopping_engines_)
    (xw, xm), y = model._tensors(fold.fitting, train_ids, model.config.deep.train_window_stride)
    (sw, sm), sy = model._tensors(fold.fitting, model.early_stopping_engines_)
    model.network_.eval()
    with torch.no_grad():
        train_rmse = float(((model.network_(xw, xm) - y) ** 2).mean().sqrt() * cap)
        stop_rmse = float(((model.network_(sw, sm) - sy) ** 2).mean().sqrt() * cap)
    curve = np.sqrt(np.array(model.history_)) * cap
    return {
        "epochs_run": int(model.epochs_run_),
        "best_epoch": int(model.best_epoch_),
        "train_rmse_cycles_eval_mode": train_rmse,
        "early_stopping_rmse_cycles": stop_rmse,
        "stopping_curve_min": float(curve.min()),
        "stopping_curve_mean_abs_epoch_jump": float(np.abs(np.diff(curve)).mean()),
    }


def metrics_from_csv(metrics_dir: Path) -> dict:
    """Epoch counts, best epochs, and RUL-band bias from the saved CV tables."""
    metrics = pd.read_csv(metrics_dir / "cv_metrics.csv")
    deep = metrics[metrics["model"].isin(["mlp", "lstm", "gru", "cnn"])]
    table = deep.groupby("model")[["rmse", "epochs", "best_epoch"]].agg(["mean", "min", "max"])
    bands = pd.read_csv(metrics_dir / "cv_bands.csv")
    bands = bands[bands["model"].isin(["mlp", "lstm", "gru", "cnn"])]
    return {
        "epochs": {f"{a}.{b}": v for (a, b), v in table.round(2).to_dict().items()},
        "band_bias": bands.pivot(index="rul_band", columns="model", values="bias")
        .round(2)
        .to_dict(),
        "band_rmse": bands.pivot(index="rul_band", columns="model", values="rmse")
        .round(2)
        .to_dict(),
    }


def main() -> None:
    """Run the checks on one fold and save the findings."""
    parser = dataset_parser(__doc__)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=["cnn", "mlp", "lstm"])
    args = parser.parse_args()
    data, config = load_data_config(args.subset), load_training_config()
    train = add_training_rul(
        load_observations(raw_paths(data.raw_dir, data.subset)[0]), config.rul_cap
    )
    fold = next(
        f for f in protocol_folds(train, config) if (f.repeat, f.fold) == (args.repeat, args.fold)
    )
    cap, report = config.rul_cap, {"fold": [args.repeat, args.fold], "saved_tables": {}}
    report["saved_tables"] = metrics_from_csv(data.metrics_dir())
    for name in args.models:
        seed = config.seed + 1000 * fold.repeat + fold.fold
        model = DeepRegressor(name, config, seed).fit(fold.fitting)
        estimate = model.predict(fold.validation, fold.endpoints.index)
        rmse = float(np.sqrt(np.mean((estimate - fold.endpoints["rul"].to_numpy()) ** 2)))
        entry = {"fold_rmse": rmse, **fit_summary(model, fold, cap)}
        if name == "cnn":
            train_ids = np.setdiff1d(
                fold.fitting["unit_id"].unique(), model.early_stopping_engines_
            )
            (xw, xm), _ = model._tensors(fold.fitting, train_ids, config.deep.train_window_stride)
            vw, vm = (
                torch.from_numpy(a)
                for a in model.builder_.transform(fold.validation, fold.endpoints.index)
            )
            batch = slice(0, 2048)
            padded = (~xm).any(dim=1)
            entry["padding_rates"] = padding_rates(model, fold)
            entry["conv1d_input_shape"] = conv_input_shape(model, xw[:64], xm[:64])
            entry["expected_shape"] = [64, model.builder_.n_features, config.deep.window]
            entry["train_eval_gap_training_windows"] = train_eval_gap(
                model, xw[batch], xm[batch], cap
            )
            entry["train_eval_gap_validation_cutoffs"] = train_eval_gap(model, vw, vm, cap)
            entry["padding_value_sensitivity_cycles"] = padding_value_sensitivity(
                model, xw[padded][:512], xm[padded][:512], cap
            )
            entry["batchnorm_vs_padding"] = batchnorm_padding_effect(
                model, xw[padded][:512], xm[padded][:512]
            )
            entry["batchnorm_vs_padding_random_batch"] = batchnorm_padding_effect(
                model, xw[batch], xm[batch]
            )
        if name == "cnn":
            # Diagnostic only: never adopted. Does a patience that cannot trigger change the curve?
            patient = dataclasses.replace(
                config, deep=dataclasses.replace(config.deep, patience=config.deep.max_epochs)
            )
            long_run = DeepRegressor(name, patient, seed).fit(fold.fitting)
            long_estimate = long_run.predict(fold.validation, fold.endpoints.index)
            entry["full_length_run_without_early_stopping"] = {
                "fold_rmse": float(
                    np.sqrt(np.mean((long_estimate - fold.endpoints["rul"].to_numpy()) ** 2))
                ),
                **fit_summary(long_run, fold, cap),
            }
        report[name] = entry
        print(name, json.dumps(entry, indent=1, default=float))
    target = data.metrics_dir() / "cnn_diagnosis.json"
    target.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print("Wrote", target)


if __name__ == "__main__":
    main()
