# Changelog

## Unreleased

- Day 3 FD001 to FD003 transfer (ADR 012): added `evaluation/transfer.py` (source-fitted predictors with unchanged sensor selection and scaling, protocol-aligned transfer predictions, sensor shift report, inferred end-of-life clusters), `evaluation/transfer_card.py` (paired engine-bootstrap transfer penalty, band bias, cluster comparison, conformal shift), `scripts/evaluate_transfer.py`, `scripts/diagnose_transfer_sensor.py`, and the `transfer` figure stage. In-domain FD003 CV reuses `evaluate_cv.py --subset FD003`. The FD003 official test is never read.
- Day 3 conformal prediction intervals (ADR 011): added `evaluation/conformal.py` (cross-conformal M1 symmetric, M2 asymmetric, M3 Mondrian; equal engine weights; finite-sample quantiles), `scripts/evaluate_conformal.py` (CV tables and the pre-set selection rule), `scripts/evaluate_conformal_test.py` (one-shot official scoring with a rerun guard), `DeepBundle.predict_interval` reading `day2_selected_conformal.json`, and the `conformal` figure stage. M1 was selected on GRU CV; the official test coverage was 91.0% at the 90% level. No model was refitted and the Day 2 selection is unchanged.
- Day 3 Transformer baselines (ADR 010): added `transformer` (encoder over time steps, learnable positions, masked mean pooling) and `patchtst` (channel-independent, patch 6 / stride 3, 9 patches at W=30, shared encoder) with padding excluded through key-padding masks, registered in `DEEP_MODELS` with fixed `deep.models` settings. `transformer` ran with the full protocol (5th, main RMSE 20.49); `patchtst` was not run because its projected time exceeds the 45-minute limit. Selection, `COMPLEXITY_ORDER`, and the official test are unchanged.

- Day 3 CNN diagnosis (ADR 009): added `scripts/diagnose_cnn.py` (single-fold checks of padding, BatchNorm, axes, masking, and early stopping) and `cnn_v2`, a CNN with `MaskedBatchNorm1d` whose statistics ignore padded steps, with `cnn` hyperparameters unchanged. `cnn` stays. `evaluate_cv.py --models cnn_v2` and the card list both. Tests cover Conv1d axis order, masked BatchNorm, padding invariance, and repeatable eval predictions. The Day 2 selection and official test are untouched.
- Day 2 final selection: added `aeropredict.evaluation.selection` and `scripts/select_model.py` (frozen rule, ADR 008), `aeropredict.evaluation.final` and `scripts/final_evaluation.py` (refit family-best variants on all 100 training engines, three seeds and fixed epochs for deep models, one official test scoring), the seed-ensemble `aeropredict.deep.bundle` with a Day 1-style `predict(observations)`, the `final` figure stage, and `notebooks/04_cv_and_deep_models.ipynb`. The Day 1 official-test table and bundle are unchanged.
- Added `train_window_stride` and `num_threads` to the `deep` config (speed-only, shared by all deep models) and recorded them in an ADR 007 addendum. Ran MLP, CNN, LSTM, and GRU with the full protocol; the benchmark card compares 15 folds again.
- Added masked LSTM, GRU, and 1D-CNN networks with per-model settings under `deep.models` (replacing `mlp_hidden`/`mlp_dropout`), parameter-count logging, and `fit_seconds`, `epochs`, `best_epoch`, `parameters` columns in `cv_metrics.csv` for deep models. `evaluate_cv.py --models` accepts `lstm`, `gru`, and `cnn`.
- Added the optional `dl` extra and `aeropredict.deep`: causal sliding windows with edge padding and masks (`windows.py`), a seeded AdamW/MSE trainer with early stopping on held-out fitting engines (`training.py`), and a validation MLP (`models.py`). Settings live in the new `deep` section of `configs/training.yaml`. Recorded ADR 007.
- `scripts/evaluate_cv.py` gained `--models` and `--quick`, and merges new predictions into the saved CV tables instead of overwriting them. The benchmark card compares candidates on their common folds when coverage differs.
- Added `aeropredict.evaluation.benchmark`: benchmark card with fold mean/std, engine-level bootstrap intervals, RUL-band errors, rank stability (first places, Kendall tau), and paired comparisons against the best candidate. Ranking uses true RUL ≤ `protocol.selection_max_rul` (150); RUL > 150 is reported separately (ADR 006 addendum).
- `scripts/evaluate_cv.py` writes `benchmark_card.json` and `.md` after CV and accepts `--card-only`. `scripts/generate_figures.py --stage benchmark` adds two figures.
- Enforced a PR-only agent workflow: documented it in `AGENTS.md`, added `CLAUDE.md`, and denied merge and protected-branch push commands in `.claude/settings.json`.

## 2026-12-11 · Day 2

- Added repeated GroupKFold (5 folds x 3 seeds) and seeded multi-cutoff validation sampling over true RUL 5–200, with a `protocol` section in `configs/training.yaml` and a selectable `day1_holdout` protocol.
- Added `aeropredict.evaluation.cross_validation`, `scripts/evaluate_cv.py`, and cutoff-level predictions, fold metrics, summaries, and RUL-band errors under `artifacts/metrics/FD001/`.
- Added tests for engine disjointness, once-per-repeat validation, cutoff range, and causal features. Recorded ADR 006. The official test set was not used.

## 2026-12-10 · Day 1

- Established package metadata, dependency groups, ignore rules, code license, and agent collaboration workflow.
- Added checksum-verified NASA C-MAPSS acquisition, schema and trajectory audits, and verified train/test label preparation for FD001–FD004.
- Implemented causal time-series features and benchmarked Dummy, Linear Regression, Random Forest, and XGBoost on FD001 with grouped validation and official endpoint scoring.
- Added three executable notebooks, thirteen EDA and evaluation figures, and a reloadable model bundle with feature metadata.
- Recorded measured results, source provenance, reference environment, limitations, and next-stage priorities.
