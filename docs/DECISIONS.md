# Architecture decision records

## ADR 001 · Python package and local artifacts

- **Context**. Experiments must be repeatable through both notebooks and scripts.
- **Decision**. Use a `src`-layout Python package, editable installs, and checked-in configuration. Keep raw data, generated metrics, and weights local.
- **Alternatives**. Notebook-only workflows and an experiment tracking service.
- **Rationale**. Scripts, notebooks and tests share the same implementation.
- **Trade-offs**. Workstations install the package and regenerate local outputs.
- **Status**. Accepted.

## ADR 002 · Immutable C-MAPSS source

- **Context**. Three files per subset define the observation and label relationship. Hosts and access methods may behave differently.
- **Decision**. Prefer NASA-linked sources, verify the inner ZIP against a known SHA-256, persist source and file digests, and support checksum-verified manual archives. Count engines from the actual files.
- **Alternatives**. Vendored data and a third-party repackaged CSV.
- **Rationale**. Verified source bytes preserve the benchmark and its exact row ordering.
- **Trade-offs**. Download availability depends on external hosts and access paths. Changes to archive contents require deliberate verification.
- **Status**. Accepted.

## ADR 003 · Engine-level validation at simulated observation cutoffs

- **Context**. Consecutive observations share engine identity and future failure offsets. True official test trajectories are truncated.
- **Decision**. Use seeded GroupShuffleSplit on the official training engines. At validation time score one seeded cutoff per engine between 35% and 75% of complete lifetime. Use the uncapped failure distance as validation truth.
- **Alternatives**. Row-wise splitting, GroupKFold, and scoring every validation cycle.
- **Rationale**. An engine-disjoint holdout avoids memorizing its history. Nonterminal validation targets reflect the official one-observation-per-engine task and give engines equal weight.
- **Trade-offs**. Twenty validation engines give a noisy estimate. Cutoffs derived from a fraction of known lifetime have a different RUL distribution from NASA's test cutoffs. The future lifetime is used only to define validation observations and supervised labels.
- **Status**. Accepted for Day 1. Multi-seed grouped evaluation comes next.

## ADR 004 · Causal sensor features and explicit target ablation

- **Context**. Early-life measurements can hide the distance to failure, and sensors have heterogeneous units and resolution.
- **Decision**. Compare linear RUL with a 125-cycle piecewise training cap and snapshot with temporal features. Keep common uncapped validation and test targets. Fit sensor filtering on the fitting engines using one unique value or near-constant spread and modal share.
- **Alternatives**. A fixed published sensor drop list, standardizing before selection, and model inputs normalized by complete lifetime.
- **Rationale**. The 125-cycle plateau is a documented C-MAPSS baseline choice. Both target definitions face identical scoring labels. Modal share protects small-scale sensors from elimination solely because their raw standard deviation is small. [Example cap in C-MAPSS literature](https://www.mdpi.com/2226-4310/11/10/809).
- **Trade-offs**. The cap is a modeling assumption and can lead to early-life bias. Sensor removal is dataset- and fitting-split-specific. Feature permutation is affected by redundancy.
- **Status**. Accepted.

## ADR 005 · Selection, refit, and release

- **Context**. A reusable baseline must preserve its evaluation boundary and preprocessing.
- **Decision**. Rank by validation RMSE, use PHM as the secondary criterion, refit one variant per family, and persist the validation winner with its full preprocessing. Check its loaded predictions against scored predictions.
- **Alternatives**. Selecting by PHM alone, selecting on the official test set, and saving bare estimator weights.
- **Rationale**. The endpoint RMSE comparison is interpretable in cycles and the secondary score exposes asymmetric risk. The trained estimator and preprocessing remain coupled.
- **Trade-offs**. Optimizing RMSE does not guarantee the lowest PHM cost. Joblib bundles depend on the recorded versions and should come from trusted runs.
- **Status**. Accepted.

## ADR 006 · Repeated grouped CV with multi-cutoff validation

- **Context**. Day 1 validation used one GroupShuffleSplit (20 engines) and one cutoff per engine at 35–75% of life. Validation truth spanned 44–150 cycles and omitted short RUL. Linear Regression won validation, while XGBoost won the official test, so the selection was unreliable.
- **Decision**. Evaluate with 5-fold shuffled GroupKFold repeated over 3 seeds (`seed + repeat`) on the official training engines, so each engine validates once per repeat and never shares a fold with its fitting engines. In each validation engine, draw K=5 seeded cutoffs, one per equal stratum of the admissible cycles whose true RUL (`lifetime - cycle`) lies in [5, 200]. The random stream depends on `(seed, repeat, unit_id)` only. Fit sensor selection, imputation, and scaling per fold on fitting engines only, reusing `EngineFeatures` and `make_regressor`. Settings live under `protocol` in `configs/training.yaml`. The Day 1 protocol stays selectable as `day1_holdout` (`--protocol day1_holdout`). Never open the official test files or `RUL_FD001.txt` during this evaluation.
- **Alternatives**. More GroupShuffleSplit repeats, scoring every validation cycle, and fractional cutoffs of lifetime.
- **Rationale**. Repetition measures split variance and rank stability. Stratified RUL cutoffs cover short and long RUL and make validation comparable with the official test range. Cutoffs derive from complete training histories, not NASA labels.
- **Trade-offs**. Cutoffs within one engine are correlated, so fold-level metrics are the independent units (15 folds, and repeats reuse engines). Uniform RUL coverage up to 200 differs from the test distribution and penalizes capped-target models for RUL above the 125 cap. Cost is about 25 minutes for FD001 on the reference workstation.
- **Status**. Accepted. Day 1 official test results remain a historical record.

### ADR 006 addendum · Selection uses true RUL ≤ 150 only

- **Context**. The cutoff range reaches true RUL 200, but the maximum RUL in the NASA FD001 test labels is 145. Models trained on the 125-cycle piecewise target are structurally penalized above roughly 150, which distorted the overall ranking against linear-target models.
- **Decision**. Ranking and selection metrics are computed only on cutoffs with true RUL ≤ `protocol.selection_max_rul` (150, in `configs/training.yaml`). The RUL > 150 band is reported separately in the benchmark card and never used for selection. Cutoff sampling is unchanged.
- **Rationale**. The selection population should match the RUL range a deployed model faces on the official test, and the cap penalty should not decide between models.
- **Trade-offs**. The threshold is derived from the published test label range, not from the test predictions. Candidates that handle RUL > 150 well get no credit for it in the main ranking.

## ADR 007 · Windowed deep learning pipeline

- **Context**. Tabular baselines use hand-built rolling features. Sequence models (LSTM, GRU, CNN) need raw sensor windows and a shared, leak-free training loop before architectures are compared fairly.
- **Decision**. Add `aeropredict.deep` behind the optional `dl` extra (`torch>=2.4`); only `deep/training.py` and `deep/models.py` import torch, so the base install and CI run without it. `deep/windows.py` (NumPy only) builds one window of the last W=30 cycles (`deep.window`) per observation from the current and earlier cycles of the same engine; shorter histories are edge-padded with the first observation and a boolean mask marks real steps. Sensor selection reuses `EngineFeatures`, and median imputation plus standardisation are fitted on the fold's fitting engines only. Training target is the piecewise RUL (cap 125), scaled by the cap. Validation windows end at the protocol cutoffs, built from the validation engine's own history. `DeepRegressor` trains with AdamW and MSE, seeds Python/NumPy/torch with deterministic kernels, and holds out 15% of the fitting engines for early stopping; fold validation engines never enter either side. Predictions are clipped at 0. All settings live under `deep` in `configs/training.yaml`. `evaluate_cv.py --models mlp [--quick]` merges deep predictions into `cv_predictions` with `feature_mode=window`, `target=piecewise`, replacing only rows of the models being re-run. When candidates cover different folds (quick mode), the benchmark card compares them on their common folds only.
- **Alternatives**. Torch as a core dependency, using validation engines for early stopping, per-sample padding masks fed to every network, and a separate predictions file for deep models.
- **Rationale**. Shared windowing, scaling, seeding, and early stopping make later architecture comparisons differ only by network. Keeping validation engines out of early stopping preserves the fold's held-out status.
- **Trade-offs**. Early stopping uses fewer engines for fitting. A small MLP is a pipeline check, not a tuned model. Quick-mode MLP results cover one repeat, which narrows the common-fold card to five folds. Determinism is requested for CPU; GPU kernels may still differ.
- **Status**. Accepted. LSTM, GRU, and CNN follow.

### ADR 007 addendum · Sequence models and fixed hyperparameters

- **Decision**. `deep/models.py` adds an LSTM and a GRU (2 layers, hidden 64, dropout 0.2) and a 1D-CNN (three Conv1d blocks of 32/64/64 channels, kernel 5, ReLU, BatchNorm, masked global average pooling). The recurrent models shift each left-padded window to its first real step and pack it by true length, so the head reads the last real step and padded values cannot affect the output. The CNN multiplies inputs and every block output by the mask. Per-model settings live under `deep.models` in `configs/training.yaml` and parameter counts are logged (MLP 31.0k, CNN 33.7k, GRU 40,577, LSTM 54.1k).
- **No tuning on CV results**. These values were fixed before any CV run and must not be adjusted by looking at CV scores. Tuning is a separate Day 6 task with Optuna.
- **Compute rule**. A model whose projected full run (3 repeats × 5 folds) exceeds 30 minutes on the reference workstation is not run without approval.

### ADR 007 addendum · Speed-only training settings

- **Decision**. All deep models (MLP, LSTM, GRU, CNN) share `train_window_stride: 2` (training windows from every second cycle of each engine; validation cutoffs and early-stopping windows are unchanged), `batch_size: 256`, and `num_threads: 10` (the reference CPU's physical cores). Windows are pre-built tensors batched by hand, so no DataLoader or worker processes are involved (equivalent to `num_workers=0`, safe on Windows). `max_epochs` and `patience` are unchanged.
- **Rationale**. These settings were chosen for speed before looking at any CV score of the sequence models and are not tuned. Halving the training windows halves an epoch's cost.
- **Trade-offs**. Neighbouring windows overlap almost completely, so the loss of information is small but not zero. MLP results from before this change used stride 1 and are not directly comparable.

## ADR 008 · Day 2 model selection

- **Context**. All candidates ran under the same protocol (5 folds × 3 repeats, five cutoffs per engine, main metric RMSE at true RUL ≤ 150, 15 common folds). The official test set had not been opened since Day 1. The selection must be frozen from CV alone, before test scoring.
- **Decision**. The rule is implemented in `aeropredict.evaluation.selection` and applied by `scripts/select_model.py`, which reads only the benchmark card and CV metrics: (a) the lowest mean CV main RMSE leads; (b) candidates whose paired engine-bootstrap RMSE difference to the leader has a 95% interval containing 0 count as equal to it, and among them the lowest mean per-cutoff PHM penalty wins; (c) PHM values within 5% of that minimum are tied and the simplest, fastest-training family wins (order: linear_regression, mlp, cnn, random_forest, xgboost, lstm, gru, declared before the outcome was known). The Dummy baseline is excluded.
- **Outcome** (`artifacts/metrics/FD001/selection.json`). **GRU window piecewise** is selected (CV RMSE 17.33 ± 1.53, 5 first places). No candidate is equal to it by rule (b); LSTM is close, with a paired interval of [+0.003, +1.12] and a higher PHM (6.78 vs 5.27), so the choice would be the same under a rule that counted it as equal. Best CV variant per family, with the epoch count used to refit it (median of the per-fold best epochs): Linear temporal piecewise (22.34), RF temporal piecewise (20.50), XGBoost temporal piecewise (19.58), MLP window (18.43, 20 epochs), CNN window (26.10, 12 epochs), LSTM window (17.92, 28 epochs), GRU window (17.33, 26 epochs).
- **Final training**. Each family's best variant is refit on all 100 official training engines. Deep models use the fixed epoch count above with no early-stopping holdout, three seeds (42, 43, 44), and the mean of the seeds as the test prediction. Hyperparameters are not changed.
- **Test protocol**. The 100 official test endpoints are scored once, after this ADR is pushed. If another model scores better on the test, that is reported as an observation and the selection is not changed.
- **Alternatives**. Selecting by PHM, selecting on the official test, and selecting by the best seed.
- **Trade-offs**. The 5% PHM tolerance and the complexity order are judgement calls. Paired intervals reflect engine sampling, not refit variance. The fixed epoch count comes from an 85% fitting split and is applied to 100% of the engines.
- **Status**. Accepted.


## ADR 009 · CNN diagnosis

- **Context**. The Day 2 1D-CNN ranks 10th in CV (main RMSE 26.10; all-RUL fold RMSE 36.6 against 29.3 GRU, 29.1 LSTM, 30.5 MLP) and last on the official test. Hyperparameters are frozen (ADR 007) and are not tuned here. This ADR looks for an implementation defect only. Evidence comes from `scripts/diagnose_cnn.py` (repeat 0, fold 0, chosen before running; training engines only, official test unopened) and the saved `cv_metrics.csv` and `cv_bands.csv`.
- **Status**. Accepted. The diagnosis (committed of the Day 3 branch) was written before any code change; the outcome section was added after the `cnn_v2` run.

### Hypotheses and results

| # | Hypothesis | Test | Result |
| --- | --- | --- | --- |
| H1 | BatchNorm statistics are contaminated by padded steps | Compare per-layer BN statistics over all steps with statistics over real steps only | **Confirmed, but small.** 14.4% of training windows (7.2% of steps) contain padding. On ordinary batches the mean shift is 0.04 std and the variance ratio 0.95. Only on a batch made of padded windows (50% padding) does it reach 0.26 std and 0.61. Padded positions are masked after each block but still enter BN's mean and variance, which breaks the documented invariant that padded steps contribute nothing |
| H2 | BN behaves differently in train and eval mode | Same batch in `eval()`, with batch-statistics BN, and in full `train()` | **Not a defect.** Repeated `eval()` predictions are identical (maximum difference 0.0 cycles on 2,048 training windows and on the 100 cutoffs). Eval versus batch-statistics BN differs by 1.4 cycles on training windows and 5.6 on the 100 validation cutoffs, whose batch statistics differ from the training running statistics because cutoffs are spread over the whole life. This is expected BN behaviour |
| H3 | Masked pooling is wrong | Overwrite padded values with random N(0, 50²) noise and compare outputs | **Eliminated.** Maximum output change 0.0 cycles. The pooled mean divides by the real step count |
| H4 | Axes are swapped | Hook on the first Conv1d | **Eliminated.** Input shape (64, 15, 30) is (batch, sensors, time), as required |
| H5 | Early stopping fires too early or the model is under-trained | Epoch statistics from `cv_metrics.csv`; one fold with a patience that cannot trigger (40 epochs) | **Eliminated as the cause.** CNN stops after 20.5 epochs on average (best 14.5; MLP 26.5/20.9, LSTM 32.5/27.2, GRU 30.7/24.8) and its best epoch is 4 or 5 in two of the 15 folds. Its early-stopping curve is noisy (mean epoch-to-epoch jump 2.6 cycles against 0.8 MLP and 0.5 LSTM). In the diagnosis fold, training 40 epochs gives early-stopping RMSE 20.1 against 21.4, and fold RMSE 32.6 against 33.4, so longer training does not close the gap |
| H6 | The error is systematic (early or late) | RUL-band bias from `cv_bands.csv` | **Observed.** Bias in cycles (CNN / GRU): 0–25: +5.6 / +1.0, 25–50: +16.7 / +4.3, 100–150: −20.9 / −14.9, 150+: −59.7 / −53.9. RMSE at 0–25 is 17.0 against 5.2 and at 25–50 28.7 against 12.4. The CNN predicts too late close to failure and too early far from it, so it compresses toward the middle of the range |

### Fit versus generalisation (diagnosis fold)

| Model | Training RMSE (eval mode) | Early-stopping engines RMSE | Cutoff RMSE (all RUL) |
| --- | ---: | ---: | ---: |
| CNN | 6.0 | 21.4 | 33.4 |
| MLP | 9.7 | 15.7 | 25.7 |
| LSTM | 9.8 | 11.7 | 27.9 |

The CNN fits its training windows best and generalises worst: it overfits, it is not under-trained. No tested defect explains a 10-cycle generalisation gap. The most plausible reading is that the fixed design (no temporal position in the pooled summary, global average over 30 steps) generalises poorly to unseen engines, which would be a hyperparameter and architecture question for Day 6, not a bug.

### Conclusion and plan

Only H1 is a real implementation defect, and it is small, so it is unlikely to explain the whole gap. It violates the model's own stated invariant, so correcting it is a correctness change independent of any score. The plan is a model `cnn_v2` that computes BatchNorm statistics over real steps only (masked BatchNorm), leaves channels, kernel, dropout, learning rate, batch size and epochs unchanged, keeps `cnn` and its predictions, and runs the full protocol once. If `cnn_v2` stays far behind, the conclusion is that this CNN does not fit these data with these settings.

- **Correction**. A first version of the check ran train-mode passes on the live network, which updated its BatchNorm running statistics and produced a spurious 0.77-cycle difference between two eval calls; I wrongly called it float noise. The script now runs train-mode passes on copies.
- **Limits**. One fold and one seed for the mechanism checks; the saved tables cover all 15 folds. The diagnosis uses all-RUL fold RMSE for the model comparison, whereas the card ranks on RUL ≤ 150. Whether average pooling is the cause was not tested because that would change the architecture.

### Outcome of the fix

- **Change**. `cnn_v2` (`MaskedCNNv2`, `MaskedBatchNorm1d` in `deep/models.py`) normalises with mean and variance over real steps only, in training and in the running statistics. Channels (32/64/64), kernel 5, dropout 0.2, learning rate, weight decay, batch size, epochs, patience, and stride are identical to `cnn` (`deep.models.cnn_v2` repeats the `cnn` values, and a test asserts they match). The reason is correctness (H1 broke the stated invariant), not a score. `cnn` and its predictions are kept.
- **Full protocol** (15 folds, same cutoffs, `evaluate_cv.py --models cnn_v2`, about 3 min; the official test was not opened). Main RMSE (true RUL ≤ 150): **cnn_v2 25.96 ± 1.74** [24.44, 27.69] against **cnn 26.10 ± 1.84** [24.63, 27.82]. Fold-level all-RUL RMSE: 36.32 against 36.56. In the 15 folds the paired fold difference is −0.24 ± 1.39 and cnn_v2 is better in 8. Epochs: 18.7 (best 12.7) against 20.5 (best 14.5). Band bias is unchanged: 25–50 +18.8 against +16.7, 150+ −59.3 against −59.7.
- **Rank**. cnn_v2 is 10th and cnn 11th of 17 candidates (GRU 17.33, LSTM 17.92, MLP 18.43 lead), with ΔRMSE vs best +8.62 and +8.77. cnn_v2 is not distinguishable from cnn, and neither is close to the leaders.
- **Conclusion**. The defect in H1 was real but is not why the CNN trails: fixing it moves the score by 0.14 cycles, which is inside the noise. Diagnosis points to overfitting and a noisy early-stopping curve under these fixed settings (training RMSE 6.0 against 21.4 on held-out engines). **This CNN, with these fixed settings, does not fit these data well.** Whether global average pooling, kernel size, depth, regularisation, or a different normalisation helps is a Day 6 tuning question. No such change was tried here.
- **Selection unchanged**. ADR 008 (GRU) is frozen and the official test stays unopened. `cnn_v2` is not in `COMPLEXITY_ORDER` in `evaluation/selection.py`, so rerunning `select_model.py` on the updated card would need that tuple extended first; it was deliberately left alone.
- **Limits**. Mechanism checks come from one fold and one seed. `cnn_v2` has one seed per fold, so differences of a few tenths of a cycle cannot be resolved. The checks do not cover pooling, depth, or receptive field.

