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


## ADR 010 · Transformer baselines

- **Context**. The deep family ranks GRU 17.33, LSTM 17.92, MLP 18.43 in CV (main RMSE, true RUL ≤ 150). Two attention-based models are added as observations under the same windows, protocol, and training loop. The Day 2 selection (ADR 008) stays frozen: these models cannot change it, `COMPLEXITY_ORDER` in `evaluation/selection.py` is not touched, and the official test is not opened. This ADR is written before any code or CV run.
- **Decision**. Two architectures in `deep/models.py`, registered in `DEEP_MODELS` as `transformer` and `patchtst`. Window (W=30), mask, standardisation, AdamW, MSE, stride 2, batch 256, learning rate, weight decay, epochs, and patience are the shared ADR 007 settings, unchanged.
  - **transformer**. A linear layer maps each step's sensor vector to d_model 64; a learnable position embedding of length W is added; a Transformer encoder with 2 layers, 4 heads, feedforward 128, dropout 0.1, GELU, pre-norm layers and a final LayerNorm; masked mean pooling over real steps; dropout 0.1 and a linear head to one scaled RUL. Expected parameters: about 70k for 15 sensors.
  - **patchtst**. PatchTST-style and channel-independent: each sensor is its own series, cut into patches of length 6 with stride 3 (W=30 gives (30−6)/3+1 = 9 patches). A shared linear layer embeds each patch to d_model 64 and a learnable position embedding over the 9 patches is added. One encoder with the same size as above (2 layers, 4 heads, feedforward 128, dropout 0.1) is applied to every sensor with shared weights (sensors are folded into the batch axis). Each sensor's patch tokens are mean-pooled over real patches, the sensor representations are concatenated (keeping sensor identity), and dropout 0.1 plus a linear layer give one value. Expected parameters: about 69k.
  - **Padding mask**. Windows are left-padded by repeating the first observation (ADR 007). In both models padded steps are set to zero before embedding and excluded as attention keys through `src_key_padding_mask`, and pooling averages over real steps only, so padded values cannot change the output. In `patchtst` a patch is masked only when all its steps are padding; a partly padded patch is kept, with its padded steps at zero. Position embeddings index the position inside the window, so the last real step is always at position W−1 (recency is encoded) and the earliest steps of a short history sit at later positions. The encoders use `enable_nested_tensor=False` so training and evaluation take the same code path. Every window has at least one real step, so no row is fully masked.
- **Why these values**. They are common defaults (d_model 64, 4 heads, feedforward 2×d_model, 2 layers, dropout 0.1, patch length 6 and stride 3 so that the 30-step window gives 9 patches) chosen before any CV run, not from scores. Size was set to be of the same order as the recurrent models (GRU 40.6k, LSTM 54.1k, MLP 31.0k parameters); the encoder stack alone (about 67k) already exceeds the GRU by about 1.7×, and the specified d_model and feedforward width could not be reduced without leaving common defaults, so the Transformers are the largest deep models. Pre-norm and GELU are the usual choices for stable training without warm-up, which the shared loop lacks.
- **No tuning**. These values are not adjusted from CV results (tuning is the Day 6 Optuna task). Parameter counts are logged.
- **Compute rule**. Both models run with `--quick` first. The full protocol (3 repeats × 5 folds) runs only if the projected time is under 45 minutes per model on the reference workstation; otherwise the projection is reported and the run waits for approval.
- **Alternatives**. A flattened patch head (PatchTST default) instead of masked pooling, shifting positions to the first real step, post-norm layers, and sizing to exactly match the GRU.
- **Trade-offs**. Models of about 70k parameters on about 7k stride-2 training windows may overfit more than the GRU, as the CNN did (ADR 009). Attention over a 30-step window is cheap, but the shared settings give no warm-up or learning-rate schedule.
- **Status**. Accepted; results follow once the runs have finished.

### ADR 010 results

- **Implementation notes**. Parameters: transformer 70,081 and patchtst 69,057 (GRU 40,577), as expected. A first PatchTST version dropped the newest steps when `(W − patch_len)` is not a multiple of the stride, which gave an all-masked row and NaN on short test windows; the leading uncovered steps are now dropped instead. For W=30 (9 patches, nothing dropped) nothing changed.
- **Compute rule applied**. Quick runs (one fold each, one repeat for transformer): transformer 299 s for 5 folds, so about 15 min for 15 folds, and it was run in full (918 s of fitting). PatchTST needed 544 s for its first fold alone (38 epochs, about 14 s per epoch), a projection of 2 to 2.5 hours for 15 folds, above the 45-minute limit. It was **not** run; I stopped the quick run after its first fold and its predictions were never saved. Its one-fold early-stopping RMSE (14.2 cycles, fold 0, not a CV result) is an anecdote only. A full run needs approval.
- **transformer, full protocol** (15 folds, official test unopened). Main RMSE (true RUL ≤ 150) **20.49 ± 1.65** [19.54, 21.63]: 5th of 22 candidates, behind GRU 17.33, LSTM 17.92, MLP 18.43 and XGBoost 19.58, level with Random Forest temporal (20.50). ΔRMSE vs GRU +3.18 [+2.45, +3.90], so it is not equal to the best. The Day 2 selection and `COMPLEXITY_ORDER` are unchanged; this is an observation.
- **Reading**. Under shared settings with no warm-up and about 70k parameters, plain attention over the window does not beat the GRU, the LSTM, or the MLP on 7k stride-2 windows. It is worst close to failure (RUL below 30: RMSE 8.8 against 5.5 for GRU and MLP). It does not show the CNN's overfitting pattern (see PROJECT_STATE). No conclusion about PatchTST.
- **Limits**. One seed per fold, untuned values, intervals reflect engine sampling only, and `patchtst` has no CV result.

## ADR 011 · Conformal prediction intervals

- **Context**. Models return one RUL number. Maintenance planning needs a range with a stated coverage, and the dangerous error is an engine failing earlier than the interval allows. Out-of-fold (OOF) predictions already exist for every candidate (`cv_predictions.csv`, 5 folds × 3 repeats, five cutoffs per engine), so intervals can be calibrated without refitting any model. This ADR is written before any code.
- **Notation**. For one cutoff, `pred` is the model's RUL estimate and the signed residual is `r = true − pred`. An interval is `[max(0, pred + q_lo), pred + q_hi]`. The **dangerous side** is a true RUL below the lower bound (the engine fails sooner than predicted).
- **Calibration (cross-conformal, CV+ style)**. For an engine in fold `f` of repeat `ρ`, the calibration residuals come from the OOF predictions of the other folds of the same repeat `ρ`. Engines are disjoint across folds within a repeat, so no calibration residual belongs to, or was predicted by a model that saw, the target engine. Only calibration cutoffs with true RUL ≤ `protocol.selection_max_rul` (150) are used, in line with ADR 006's addendum and the official test range (maximum 145); the 125-cap bias above 150 would otherwise dominate the upper quantiles. Each engine carries equal total weight in calibration: a residual's weight is `1 / (the engine's calibration cutoffs)`, which is 1/5 when all five cutoffs are present.
- **Quantile**. The weighted quantile with the finite-sample rule: with total weight `W`, sort residuals and take the smallest value whose cumulative weight reaches `level × (W + 1)`; when that exceeds `W` the quantile is infinite. For two-sided methods the miscoverage `α = 1 − level` is split `α/2` on each side (the lower quantile is the negated upper quantile of `−r`).
- **Methods** (all compared).
  - **M1 symmetric**. `q` is the quantile of `|r|` at `level`; interval `pred ± q`.
  - **M2 asymmetric**. Separate lower and upper quantiles of the signed residual, each at `1 − α/2`.
  - **M3 Mondrian**. M2 computed separately inside buckets of the **predicted** RUL: [0, 40), [40, 80), [80, 125), [125, ∞), fixed now. A cutoff uses the calibration residuals whose own prediction falls in the same bucket. Buckets use the prediction, never the true RUL, which would leak the label. When a bucket's quantile would be infinite (too little calibration weight), that side falls back to the pooled M2 quantile.
- **Levels**. 80% and 90%. The lower bound never goes below 0.
- **Metrics**. Coverage, mean width, dangerous-side rate, overall and by true-RUL band (0–30, 30–80, 80–150, 150+), mean ± std over the 15 folds. Selection metrics use cutoffs with true RUL ≤ 150; the 150+ band is reported but never used. Computed for GRU, LSTM, MLP, and XGBoost temporal piecewise; **the method is selected from GRU only**.
- **Selection rule** (GRU, CV only). A method is eligible when its mean coverage on cutoffs with true RUL ≤ 150 is within ±2 percentage points of the target at **both** levels. Among eligible methods the narrowest mean width over cutoffs with true RUL in [0, 80) at the 90% level wins; widths within 2% (relative) of the narrowest are tied, and ties go to the simpler method (M1 < M2 < M3). If none is eligible, the method with the smallest worst-case coverage deviation is taken.
- **Official test**. Opened once, only for the selected method and the GRU, after the CV results and the choice have been committed and pushed. Calibration uses all GRU OOF residuals (all repeats; each engine's weights sum to 1 across repeats). The method is not changed after seeing the test result. The script refuses a second run without `--force`.
- **Alternatives**. Split conformal on one hold-out (fewer calibration engines), full CV+ with per-fold predictions at test time (needs the fold models), and conformalised quantile regression (needs refitting).
- **Trade-offs**. The OOF predictions come from models fitted on about 68 engines (80 minus the early-stopping engines), whereas the official predictions come from three-seed ensembles fitted on all 100; the ensemble is probably more accurate, so test intervals are likely somewhat conservative (wide). Calibration cutoffs are stratified uniformly over RUL 5–150, unlike the test distribution, so coverage is marginal and may differ by band. Cutoffs within an engine are correlated, repeats reuse engines, and 100 test engines give a coverage estimate with a standard error of about 3 points at 90%.
- **Status**. Accepted. CV results, the selected method, and the single official test scoring are recorded below.

### ADR 011 CV results and selected method

Computed with `python scripts/evaluate_conformal.py --subset FD001` from the saved OOF predictions (15 folds; coverage, width, and dangerous-side rate on cutoffs with true RUL ≤ 150; mean ± std over folds). The official test was not opened.

| Model | Method | Level | Coverage | Width | Danger side | Width 0–80 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GRU | M1 symmetric | 80% | 80.8 ± 6.0% | 44.4 ± 2.9 | 8.4 ± 5.0% | 43.2 |
| GRU | M1 symmetric | 90% | 90.8 ± 3.7% | 58.3 ± 2.4 | 3.6 ± 2.9% | 56.0 |
| GRU | M2 asymmetric | 80% | 82.0 ± 5.7% | 46.0 ± 2.7 | 9.2 ± 5.5% | 45.0 |
| GRU | M2 asymmetric | 90% | 91.7 ± 3.9% | 61.3 ± 2.4 | 4.4 ± 4.0% | 59.2 |
| GRU | M3 Mondrian | 80% | 86.0 ± 5.2% | 47.4 ± 3.1 | 7.5 ± 4.2% | 37.0 |
| GRU | M3 Mondrian | 90% | 94.8 ± 3.3% | 64.6 ± 2.9 | 2.7 ± 3.2% | 56.7 |

- **Selection (GRU only)**. M1 (+0.8 / +0.8 points of coverage deviation) and M2 (+2.0 / +1.7) are eligible; M3 over-covers (+6.0 / +4.8) and is not. Over the 0–80 band at 90%, M1 (56.0) is narrower than M2 (59.2) by more than the 2% tie margin. **M1 symmetric is selected.** The simplest method also happens to be the narrowest eligible one, so the tie-break to simplicity was not needed.
- **Why M3 over-covers**. Buckets with little calibration weight (especially predicted RUL ≥ 125) have wide or infinite quantiles and use the pooled fallback, which is conservative; the finite-sample correction also bites in every bucket. Its 0–80 width is narrow at 80% (37.0) but its overall width is the largest.
- **By band (GRU, M1, 90%)**: coverage 100% at 0–30, 90.0% at 30–80, 88.0% at 80–150, and 4.3% above 150 (structural, from the 125 cap). At 80% the 80–150 band is under-covered (74.1%) and 0–30 over-covered: a single symmetric width is a marginal guarantee, not a conditional one. M2 and M3 do not remove this.
- **Dangerous side (true RUL below the lower bound)**: 3.6 ± 2.9% at 90% and 8.4 ± 5.0% at 80% for M1, close to the nominal half of the miscoverage (5% and 10%).
- **Other models (not used for selection)**. LSTM, MLP, and XGBoost reach 80.0–80.8% and 90.6–90.7% with M1, with widths of 44.6 / 47.1 / 50.6 at 80% and 60.4 / 61.8 / 65.0 at 90%. The GRU's better point accuracy yields the narrowest intervals; the ranking by width follows the ranking by RMSE. Details in `conformal_cv.md`.
- **Next**. The official test is scored once with M1 for the GRU. The calibration for the saved GRU bundle is written to `day2_selected_conformal.json` next to the bundle.

### ADR 011 official test result (once, M1 for the GRU)

Run after the CV results and the selection were committed and pushed (`python scripts/evaluate_conformal_test.py --subset FD001`, outputs `day3_conformal_test.json` and `day3_conformal_test_intervals.csv`). Calibration: all 1,215 GRU OOF cutoffs with true RUL ≤ 150 (every engine has total weight 1), applied to the Day 2 three-seed GRU predictions of the 100 official endpoints (true RUL 7–145). The method was not changed afterwards.

| Level | Coverage | Mean width | Dangerous side (true RUL below the lower bound) |
| ---: | ---: | ---: | ---: |
| 80% | 85.0% | 44.2 | 7.0% |
| 90% | 91.0% | 56.7 | 4.0% |

By true-RUL band (coverage / dangerous-side rate, engines): at 90%, 0–30: 100% / 0% (25), 30–80: 80.0% / 20.0% (20), 80–150: 90.9% / 0% (55); at 80%, 0–30: 100% / 0%, 30–80: 70.0% / 25.0%, 80–150: 83.6% / 3.6%.

- **Reading**. Coverage reaches the target at 90% (91.0%) and exceeds it at 80% (85.0%). With 100 engines the standard error of a coverage estimate is about 3 points at 90%, so neither deviation is significant. The CV and test numbers agree (90%: 90.8% against 91.0%).
- **Where it fails**. The 30–80 band is under-covered (80% at the 90% level, 70% at the 80% level, 20 engines each) and holds all four of the dangerous-side misses at 90% (4.0% overall). Near failure (RUL below 30) every engine is covered, but the interval is wide (mean width 47.3 cycles at 90%, with the lower bound clipped at 0), so it is of little use for deciding about an engine that is about to fail. The symmetric width is a marginal guarantee, not a per-band one.
- **The conservativeness caveat did not show**. The expected extra width from calibrating on fold models while predicting with a seed-averaged all-engines model is not visible: the width is the same ±q as in CV by construction (M1 uses one pooled quantile), and 90% coverage is on target rather than high. A real check would need per-band coverage on more than 100 engines.
- **Limits**. One method, one subset, 100 endpoints, calibration residuals from fold models and test predictions from the final model, and OOF cutoffs that are uniform over RUL 5–150 while the test distribution differs. No claim is made above 150 (the cap makes coverage structurally low there, and the test has no such engine).


## ADR 012 · FD001 to FD003 transfer

- **Context**. Every model so far was trained and scored on FD001 (one flight condition, one fault: high-pressure compressor degradation). FD003 has the same single flight condition but two fault modes (HPC and fan degradation). The question is how much a model trained on FD001 loses on engines that include a fault mode it never saw. The FD003 official test files stay closed for later use; this experiment uses the FD003 **training** engines, which are complete run-to-failure histories, as evaluation data. The design is fixed here before any code or result.
- **Families**. XGBoost temporal piecewise, MLP window piecewise, and GRU window piecewise (their best FD001 CV variants); LSTM window piecewise is added if its in-domain CV fits the time rule.
- **Transfer models**. Each family is fitted on all 100 FD001 training engines with the Day 2 settings and no change to any hyperparameter. XGBoost uses the default configuration; deep models use the Day 2 fixed epoch counts (MLP 20, LSTM 28, GRU 26, the median CV best epochs), seeds 42, 43, 44, and the seed mean as the prediction. The GRU is the existing `day2_selected.pt` bundle. Sensor selection, median imputation, and scaling are learned on FD001 and applied unchanged to FD003; nothing is refitted on FD003. Predictions are clipped at 0.
- **Evaluation points**. The FD003 training engines, split with the same protocol as FD001 (`protocol_folds`: seed 42, 3 repeats, 5 folds, five cutoffs per engine with true RUL 5-200). Cutoffs depend only on (seed, repeat, engine), so transfer and in-domain share them exactly. Main metric: RMSE on cutoffs with true RUL ≤ 150 (ADR 006 addendum); the 150+ band is reported separately. Bands: 0-30, 30-80, 80-150, 150+, with RMSE and signed bias (prediction − truth; positive means predicted too late, the dangerous direction).
- **In-domain reference**. The same families are cross-validated on the FD003 training engines with `evaluate_cv.py --subset FD003` (5 folds × 3 repeats; sensor selection and scaling fitted on each fold's fitting engines; deep models early-stopped as on FD001). XGBoost is run with all its variants and only temporal piecewise is used.
- **Main output**. Transfer penalty = transfer RMSE − in-domain RMSE, pooled over all ≤150 cutoffs of the 15 folds, with a 95% engine-level bootstrap interval (2000 resamples of the 100 FD003 engines, paired: each resample scores both models on the same engines). Fold means ± std are shown alongside.
- **Exploratory analyses (not used for any choice)**. (1) A sensor report: for each FD001-retained sensor, whether it is constant in FD003 and how far its distribution moved (mean shift in FD001 standard deviations, ratio of standard deviations, Kolmogorov-Smirnov statistic). The sensor set is not changed. (2) Failure-type structure: FD003 has no fault label, so engines are split into two groups by KMeans (k=2, standardised slopes of the FD001-retained sensors over each engine's last 30 cycles, `random_state=42`). The groups are called **inferred clusters** and are not presented as fault types; their separation is reported with the silhouette score, and transfer error and bias are compared between them. This uses end-of-life behaviour, which is future information, only to describe engines after the fact. (3) Conformal shift: the FD001-calibrated M1 intervals (ADR 011, 80% and 90%, from `day2_selected_conformal.json`) are applied to the GRU transfer predictions, and coverage and dangerous-side rate are measured. No recalibration.
- **Hyperparameters**. Unchanged. Nothing is tuned, and no decision depends on FD003 results.
- **Compute rule**. The in-domain FD003 CV runs with `--quick` first. A family whose full run is projected above 45 minutes is not run without approval. Only one training job runs at a time.
- **Alternatives**. Using the FD003 official test as the target (spends the later test), refitting scaling on FD003 (hides the shift), and a transfer penalty against a model trained on FD001 CV folds.
- **Trade-offs**. Transfer models see 100 engines while the in-domain fold models see about 68 fitting engines (80 minus the early-stopping engines), so the penalty is, if anything, understated. Deep transfer models use a fixed epoch count while in-domain models early-stop. FD003 training engines have a different life-length distribution from FD001's, so the same RUL cutoffs are not the same fraction of life. The two-cluster split is unsupervised and may not reflect the fault types.
- **Status**. Accepted; results are recorded below. `prepare_data.py --subset FD003` (the Day 1 tool) validates the schema of both FD003 files, including the test file; no FD003 test data are used for any score or model.

### ADR 012 results

Commands: `python scripts/evaluate_cv.py --subset FD003 --models xgboost mlp lstm gru` (in-domain, after a `--quick` run per family), `python scripts/evaluate_transfer.py --source FD001 --target FD003`, `python scripts/diagnose_transfer_sensor.py`. The FD003 official test was not used. `prepare_data.py --subset FD003` passed validation for both FD003 files.

- **Time**. Quick in-domain runs per fold: MLP 1.4 s, LSTM 95 s, GRU 87 s, so about 0.3, 24, and 22 minutes for 15 folds, all inside the 45-minute rule; XGBoost takes seconds. The full in-domain runs fitted 25 s (MLP), 1,352 s (LSTM), and 1,154 s (GRU); the transfer fits and scoring took 266 s. Only one training job ran at a time.
- **Transfer penalty** (RMSE at true RUL ≤ 150, in cycles; fold mean ± std; pooled penalty with 95% paired engine bootstrap):

| Family | In-domain | Transfer | Penalty [95% CI] |
| --- | ---: | ---: | --- |
| XGBoost temporal | 18.62 ± 2.70 | 26.40 ± 2.68 | +7.68 [+4.99, +10.38] |
| MLP | 18.91 ± 1.46 | 95.55 ± 16.72 | +77.67 [+60.09, +96.06] |
| GRU | 17.84 ± 1.97 | 35.24 ± 2.96 | +17.37 [+13.08, +21.16] |
| LSTM | 18.49 ± 1.79 | 36.43 ± 3.67 | +17.96 [+13.84, +21.70] |

  All four penalties are clearly above 0. The in-domain ordering (GRU best) reverses: XGBoost transfers best, the MLP collapses. The GRU and LSTM penalties are not distinguishable.
- **Direction of the error** (bias = prediction − truth; positive means predicted too late). In-domain bias stays between −10 and +8 cycles at RUL below 150. Under transfer, close to failure (true RUL 0-30) the bias is +15.0 (XGBoost), +76.8 (MLP), +32.8 (GRU), and +32.5 (LSTM) cycles, and +26 to +70 at 30-80, while 80-150 is close to in-domain (−5.9 to +0.4 except the MLP, +28.4). All the models tend to predict failure too late, the dangerous direction.
- **Inferred clusters** (exploratory; KMeans on last-30-cycle sensor slopes; silhouette 0.39, a moderate separation; not fault types). Cluster A has 57 engines with a mean lifetime of 206 cycles and cluster B has 43 engines with a mean lifetime of 302 cycles. The most separating sensors are 7, 12, 20, and 15. On cluster A the penalty is about 0 (XGBoost −2.5, MLP +0.3, GRU −0.7, LSTM −2.4). On cluster B it is large (XGBoost +19.7 [+17.2, +22.0], MLP +132.4, GRU +35.1 [+31.4, +38.8], LSTM +37.3) with biases of +24 to +126 cycles: engines that behave like FD001 transfer without loss, the transfer penalty sits in one group of longer-lived engines with different end-of-life trends. Whether that group is the fan fault mode was not established.
- **Sensor shift** (FD001 scaling; descriptive flags only, sensor set unchanged). No sensor the models use is constant in FD003, and the sensors FD001 dropped stay constant (1, 5, 16, 18, 19; sensor 10 has 4 values). Strong shifts among used sensors: sensor 6 (near-constant in FD001, 17 values in FD003: mean −10 and spread ×13 in FD001 standard deviations), sensors 7 and 12 (mean +2.0 and +2.2, spread ×3.9 and ×4.4), sensor 15 (−1.2), sensors 20 and 21 (+0.95), and a ×2.2 spread for sensors 8 and 13.
- **Single-sensor diagnostic** (not adopted). Setting sensor 6 to its FD001 mean at prediction time does not repair the transfer: GRU pooled RMSE goes from 35.3 to 45.6 (cluster B bias +30.9 to +53.2) and MLP from 96.6 to 81.0 (still collapsed). The shift is spread over several sensors, so sensor 6 is not the sole cause.
- **Conformal shift** (FD001 M1 intervals, no recalibration, GRU transfer predictions, true RUL ≤ 150). 80% intervals cover 61.0 ± 5.1% with 27.7 ± 4.9% of cutoffs below the lower bound; 90% intervals cover 69.2 ± 4.2% with 24.2 ± 4.4% below it (FD001 CV: 80.8% / 8.4% and 90.8% / 3.6%). At 90% the coverage per band is 60.1% (0-30), 56.4% (30-80), and 80.9% (80-150). The coverage guarantee does not survive this shift, and the width stays 45 and 58 cycles because the calibration cannot see it.
- **Reading**. A model fitted on FD001 should not be trusted on FD003-like engines: the loss is large, hits the near-failure region hardest, and goes in the dangerous direction. The tree model loses least, and the MLP's linear dependence on a shifted flattened window is the worst case; why trees are more robust was not tested.
- **Limits**. One source and one target, simulated data. In-domain fold models use about 68 fitting engines against 100 for the transfer models, so the penalty is probably understated. Deep transfer models use fixed epochs, in-domain models early-stop. Fold means and the bootstrap interval cover engine sampling only, with one seed per fold or three seeds averaged. The cluster analysis is exploratory and uses end-of-life behaviour, and the sensor flag thresholds (0.5 standard deviations, spread ratio outside 0.5-2) are descriptive. The FD003 official test remains unused.



## ADR 013 · Zero-shot foundation models via a health index

- **Context**. Time-series foundation models (Chronos-2, TimesFM 2.5, Moirai 2.0) forecast a series without training on it, but they do not output RUL. RUL is reached indirectly: build a health index (HI) from the sensors, forecast it ahead, and read RUL as the first step at which the forecast crosses a failure threshold. The models are never fine-tuned and the FD001 official test (and `RUL_FD001.txt`) stays closed. All settings below are fixed before any code or result and are not changed after looking at scores.
- **Health index (per fold, fitting engines only)**. A linear regression on the FD001-selected, median-imputed, standardised sensors (`WindowBuilder`, the same fitting-engine sensor filter and scaler as the deep models). Target: 1 for each engine's first 30 cycles and 0 for its last 10 cycles; cycles in between do not enter the fit. HI is then smoothed with a 5-cycle causal moving average (`min_periods=1`, only the current and earlier cycles). All forecaster inputs and the threshold use this smoothed HI.
- **Failure threshold (per fold)**. The median, over the fitting engines, of the smoothed HI at each engine's last cycle. Validation engines never enter it.
- **Forecast and RUL**. At every cutoff the smoothed HI history up to that cycle is the context. The horizon is 200 steps. Predicted RUL is the first step `h` (1 to 200) at which the **median** forecast is at or below the threshold; step `h` is the cycle `cutoff + h`, so RUL equals `h`. If it never crosses within 200 steps, RUL is 200. If the last observed HI is already at or below the threshold, the forecast is still used (the crossing is usually at step 1).
- **Interval**. The first crossing step of the 10% quantile path gives the lower RUL bound and that of the 90% quantile path the upper bound (a lower HI path crosses earlier); a path that never crosses gives 200. This is an **approximate** 80% band, not a true distribution of the first-passage time: quantile paths are marginal per step, so the crossing time of a quantile path is not the quantile of the crossing time. Its coverage is measured, not assumed. `hi_linear` has no interval.
- **Short context**. Cutoffs whose context is shorter than 10 cycles are run anyway and reported separately (the main RMSE keeps them, with a second figure excluding them).
- **Candidates**. `hi_linear`: a straight line through the last 20 HI points (fewer if the context is shorter, none if fewer than 2), extended to the threshold, rounded up and clipped to [1, 200]; a non-decreasing line gives 200 (simple reference). `chronos2_uni`: Chronos-2 (`amazon/chronos-2`, about 120M parameters), HI only. `chronos2_cov`: Chronos-2, HI as target with the selected scaled sensors as past-only covariates. `timesfm25`: TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`, 200M), HI only. `moirai2`: Moirai 2.0 small (`Salesforce/moirai-2.0-R-small`), HI only. Model sizes and checkpoints are fixed now. Batch inference is used. CLI names are `zs_hi_linear`, `zs_chronos2_uni`, `zs_chronos2_cov`, `zs_timesfm25`, `zs_moirai2`.
- **Protocol and output**. Same 5 folds × 3 repeats and cutoffs as ADR 006, written to `cv_predictions` in the existing columns (`model` = the `zs_` name, `feature_mode` = `health_index`, `target` = `zero_shot`) plus `rul_lo`/`rul_hi` columns for the interval. Existing rows are untouched. Main metric: RMSE at true RUL ≤ 150 (ADR 006 addendum). HI quality is also reported without any forecast: on the fitting engines, how close the cycle at which the smoothed HI first crosses the threshold is to the true failure cycle (and the same on validation engines).
- **Environment**. Foundation-model packages go in a separate `.venv-fm` (git-ignored), not the main venv, installed editable with the project. Imports of those packages live only under `aeropredict.zeroshot` and are lazy, so the main venv and CI run without them. A package that cannot be installed within 15 minutes is skipped and the failure and the steps tried are recorded here. Weights come from Hugging Face; no token is written anywhere. Model cards are checked for C-MAPSS in the training data and the answer is recorded as a limitation.
- **Compute rule**. `hi_linear` runs with the full protocol first. Each foundation model runs `--quick` (1 repeat × 5 folds) and its time is reported. A full run starts only if the projection is under 45 minutes; otherwise it waits for approval. One model runs at a time.
- **Alternatives**. Fine-tuning (out of scope), an HI from a trained RUL model (leaks the label model into the HI), and a per-engine adaptive threshold.
- **Trade-offs**. The HI is linear and crude, so a poor HI caps every forecaster; the threshold from last-cycle values is noisy across engines; the 200-step cap makes RUL > 150 cutoffs easy to under-estimate or miss; engines in the early life have flat HI near 1 with little signal. The interval is approximate.
- **Status**. Accepted. Installation status, limitations, and results are recorded below.

### ADR 013 results

Commands: `python scripts/evaluate_cv.py --subset FD001 --models zs_hi_linear` (main venv), then in `.venv-fm` `--models zs_<name> --quick` and the full run for each foundation model, one at a time; `python scripts/evaluate_cv.py --subset FD001 --card-only`; `python scripts/evaluate_zeroshot_report.py`; `python scripts/generate_figures.py --stage zeroshot` (in `.venv-fm`). The FD001 official test was not used, no model was fine-tuned, and no setting fixed above was changed after seeing a result. The full protocol (15 folds, 1,500 cutoffs per candidate) ran for all five candidates.

- **Installation** (Windows 11, Python 3.12.10, CPU only). All three packages installed in `.venv-fm`: `chronos-forecasting` 3.0.0 (about 4 minutes), `timesfm` 3.0.2 with the 2.5 torch model (a few minutes), `uni2ts` 2.0.0 (about 10 minutes). Weights came from public Hugging Face repositories without a token (first load: Chronos-2 about 5.4 minutes, TimesFM 2.5 about 5 minutes, Moirai 2.0 small 2.5 minutes). Problems met: (1) `uni2ts` pins `torch<2.5`, `numpy~=1.26`, `scipy~=1.11`, and `gluonts` needs `pandas<2.2`; installing it downgraded torch to 2.4.1, numpy to 1.26, and pandas to 2.1.4, which broke Chronos-2 (needs torch ≥ 2.7, numpy ≥ 2) and the project (pandas ≥ 2.2). Fix: reinstalling torch 2.15 (CPU), numpy 2.5, pandas 2.3, and scipy 1.18 over it (5 minutes). Moirai 2.0 then loaded and ran (smoke test and the full run), but `pip check` still reports the `uni2ts` and `gluonts` pin violations, so Moirai runs outside its declared versions. (2) `pyarrow` (pulled in by `datasets`) made `evaluate_cv.py` in `.venv-fm` write `cv_predictions.parquet` next to the main venv's CSV; `save_table` now keeps CSV when a CSV exists (the stray Parquet was deleted before the final runs). (3) TimesFM compiles for a horizon that is a multiple of 128, so it forecasts 256 steps and the first 200 are used; `infer_is_positive` is off because HI can be negative. Chronos-2 and TimesFM take no extra arguments beyond the ADR; Moirai uses a 512-cycle context window (longest history is 362 cycles) and Chronos-2 and TimesFM see the whole history (TimesFM up to 512). The `fm` extra in `pyproject.toml` is informational and does not resolve cleanly because of the `uni2ts` pins.
- **Time** (full protocol, 15 folds, one model at a time, CPU; forecasting time summed over folds / wall time including model load): `zs_hi_linear` 0.1 s, `zs_chronos2_uni` 47 s / 54 s, `zs_timesfm25` 132 s / 139 s, `zs_moirai2` 207 s / 216 s, `zs_chronos2_cov` 531 s / 539 s (the 15 covariates slow it about 11 times). `--quick` took 27, 55, 79, and 192 s for the same four, so every full run was projected far below the 45-minute rule and ran without waiting for approval.
- **Main result** (RMSE in cycles at true RUL ≤ 150, mean ± std over 15 folds, 95% engine-bootstrap CI, rank among 27 candidates):

| Candidate | RMSE | 95% CI | MAE | ΔRMSE vs best (GRU) | Rank |
| --- | ---: | --- | ---: | ---: | ---: |
| zs_hi_linear | 75.97 ± 2.85 | [74.01, 78.20] | 64.73 | +58.67 | 23 |
| zs_chronos2_cov | 97.54 ± 3.37 | [94.30, 100.68] | 85.76 | +80.17 | 24 |
| zs_chronos2_uni | 104.25 ± 3.59 | [101.52, 106.98] | 93.52 | +86.90 | 25 |
| zs_moirai2 | 116.44 ± 3.43 | [114.14, 118.73] | 106.82 | +99.06 | 26 |
| zs_timesfm25 | 120.03 ± 2.68 | [117.51, 122.39] | 110.82 | +102.65 | 27 |

  Every zero-shot candidate is below the Dummy baseline (43.13) and far below GRU (17.33), LSTM (17.92), MLP (18.43), and XGBoost (19.58). **The foundation models do not beat the straight-line extrapolation**: `hi_linear` is 21.6 (Chronos-2 with covariates) to 44.1 (TimesFM) cycles better, with non-overlapping intervals. Covariates helped Chronos-2 by 6.7 cycles.
- **Why: the HI and threshold, not the forecasters.** Measured without any forecast, the smoothed HI crosses the median threshold before the engine fails in only **50.3%** of fitting engines and 50.0% of validation engines, by construction of a median threshold: half of the engines end the run above it. When it does cross, it crosses 4.4 cycles before failure on average (median −5, 10th to 90th percentile −8 to 0), so the HI tracks the end of life well. A **diagnostic ceiling** (not a candidate): reading RUL from each engine's own true future HI, a perfect forecast of this HI, gives RMSE **93.4** (bias +61.3) with 51.4% of the 1,215 cutoffs never crossing (so RUL 200). The design caps every forecaster; `hi_linear` happens to beat the ceiling because its extrapolation crosses early by chance.
- **What the models do.** The forecasts are nearly flat or mean-reverting: the share of cutoffs predicted at 200 is 48% (`hi_linear`), 72% (Chronos-2 covariates), 84% (Chronos-2), 90% (Moirai), and 92% (TimesFM) (true RUL ≤ 150). Bias is +64.3 (`hi_linear`), +85.5, +93.3, +106.6, and +110.7. All five predict failure far too late, the dangerous direction. See `zeroshot_examples.png`: the HI falls steeply only in the last 50 cycles and the foundation forecasts stay level.
- **By true-RUL band** (RMSE / bias): 0-30: `hi_linear` 17.2 / +10.7, Chronos-2 cov 48.9 / +25.9, Chronos-2 67.0 / +38.0, Moirai 120.4 / +88.9, TimesFM 139.0 / +112.1; 30-80: 83.6 / +70.2, 125.1 / +115.6, 135.5 / +131.0, 145.6 / +144.5, 145.7 / +144.7; 80-150: 83.4 to 89.3 for all five (bias +80 to +87). In the 150+ band (not used for selection) the foundation models are better than `hi_linear` (31.6 against 42.1) because predicting 200 is almost right there.
- **Short context** (fewer than 10 cycles of history): only 10 of the 1,215 cutoffs at true RUL ≤ 150 (RMSE 60.9 to 63.8 on them). They change no conclusion.
- **Intervals** (the approximate 80% band, true RUL ≤ 150, 1,215 cutoffs): coverage is **7.7%** (Chronos-2 covariates), 7.1% (Chronos-2), 6.5% (Moirai), and 5.4% (TimesFM) against the 80% target, with mean widths of 27.1, 41.0, 28.0, and 32.5 cycles; 92% to 94% of true RULs fall below the lower bound (the engine fails earlier than the band says). The band is narrow where the forecast is flat at 200 (width about 0 for true RUL 80-150) and wide only near failure (width 53 to 145 at 0-30, coverage 30% to 37%). ADR 011's GRU M1 conformal interval (80%) covers 80.8% with width 44.4 and 8.4% below the lower bound. The quantile-path crossing time is not a calibrated distribution of the arrival time and these numbers show it.
- **Model-card check (C-MAPSS in training data)**. None of the three model cards (read from the Hugging Face repositories) mentions C-MAPSS, turbofan, or NASA data. They list pretraining corpora by name only: Chronos-2 uses a subset of the Chronos Datasets, a subset of GIFT-Eval Pretrain, and synthetic data; TimesFM 2.5 uses GIFT-Eval Pretrain and synthetic and augmented data; Moirai 2.0 uses a subset of GIFT-Eval Pretrain and Train, and KernelSynth synthetic series. The cards do not enumerate every constituent series, so **contamination by C-MAPSS cannot be ruled out or confirmed from them**. The forecast input is a derived health-index series rather than raw sensor channels, which weakens but does not remove the concern.
- **Limitations**. One subset, simulated data, one linear HI and one threshold rule fixed in advance. The median threshold sets a ceiling (above), so this experiment cannot say how good the foundation models would be with a better HI or threshold; it shows only that this pre-registered pipeline does not work. Quantile paths are marginal per step, so the interval is not a calibrated RUL interval. Each model ran once with one seed (the models are deterministic at inference), folds share engines across repeats, and the intervals cover engine sampling only. Moirai ran outside the versions `uni2ts` declares. No tuning, prompt, or context-length search was done.
- **Not done (needs a new ADR)**. A threshold at the 90th percentile of the end-of-life HI (so about 90% of engines cross), a nonlinear HI, or RUL read from the forecast slope. These would be post-hoc changes to the settings frozen above and must be a separate, labelled experiment.
