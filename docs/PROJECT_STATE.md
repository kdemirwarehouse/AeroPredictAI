# Project state

## Day 1 · Complete · 2026-12-10

- Verified the official C-MAPSS archive and validated FD001–FD004. All four train/test pairs passed structural, numeric, engine-cycle, and terminal-label checks.
- Built the causal feature pipeline, grouped protocol, two RUL target definitions, four baseline families, and reloadable model bundle.
- Executed three notebooks and generated 13 diagnostic figures. Two preview figures are tracked. Raw observations, full predictions, and model weights are local.
- Passed seven pytest tests plus Ruff lint and formatting checks. Checked exact post-reload agreement with the saved winner's predictions for all 100 official test engines.

| Subset | Training rows / engines | Test rows / engines |
| --- | ---: | ---: |
| FD001 | 20,631 / 100 | 13,096 / 100 |
| FD002 | 53,759 / 260 | 33,991 / 259 |
| FD003 | 24,720 / 100 | 16,596 / 100 |
| FD004 | 61,249 / 249 | 41,214 / 248 |

## FD001 findings

The 80 fitting engines contain 16,561 rows. Observed lifetimes range from 128 to 362 cycles with a median of 199. The piecewise cap changes 6,481 fitting labels (39.1%). No missing, infinite, duplicate, or disordered observations were detected in the official FD001 pair. `setting_3` was constant among fitting engines. The other two settings varied within the one simulated regime.

Six sensors were dropped for a single unique value (1, 5, 10, 16, 18, 19). Sensor 6 had two values with 98.1% at the mode and did not meet the 99% removal rule. Its linear RUL correlation was weak (−0.117) and its validation permutation mean was negative. Sensors 8 and 13 have small relative standard deviations but dozens of observed values, so the filter retained them. Sensors 11, 4, and 12 had the strongest absolute Pearson correlations with linear RUL (−0.684, −0.666, +0.658). The validation winner's largest increases in RMSE after grouped sensor permutation came from sensors 2, 4, and 21 (2.20, 2.01, 1.75 cycles). Correlation and permutation importance measure different properties and provide no evidence of causation. IQR screening flagged 8.36% of sensor 9 and 7.92% of sensor 14 readings. These observations were retained.

## Models and ablations

Validation picks the Linear Regression temporal model trained on piecewise RUL. Its validation RMSE is 18.76 and its official test RMSE is 19.87 cycles. XGBoost had the best official test RMSE (15.58) and PHM score (357.05). Validation truth spans 44–150 cycles, while official test truth spans 7–145 cycles. The validation set omits the shortest observed RUL range. This distribution difference and the small validation sample motivate a multi-split benchmark. [Full selected-model results](../README.md#baseline-results).

| Model | Linear snapshot | Linear temporal | Piecewise snapshot | Piecewise temporal |
| --- | ---: | ---: | ---: | ---: |
| Dummy | 34.25 | 34.25 | 24.97 | 24.97 |
| Linear Regression | 34.18 | 31.60 | 22.27 | 18.76 |
| Random Forest | 32.23 | 34.14 | 26.66 | 25.86 |
| XGBoost | 31.19 | 34.20 | 27.25 | 21.38 |

Entries are RMSE in cycles on the same 20 validation endpoints. The piecewise target improved every matched comparison. Temporal features helped the learned regressors with piecewise targets but did not uniformly help linear-target models. Permuting the temporal winner's rolling means, minima, and slopes increased validation RMSE by 24.34, 12.25, and 4.53 cycles, respectively. Correlated features and the small sample limit attribution. These permutations evaluate model reliance with the fitted model fixed.

## Open questions and next priorities

Day 2 protocol is implemented (see below). Next: paired comparisons of candidates across folds, cutoff-policy sensitivity, and FD002–FD004. Evaluate error distributions by RUL range and compare operational normalization for FD002/FD004 inside training folds. Preserve the Day 1 official test comparison as a fixed historical benchmark. [Roadmap](ROADMAP.md).

## Day 2 · Robust evaluation protocol · 2026-12-11

`python scripts/evaluate_cv.py --subset FD001` runs 5-fold × 3-repeat GroupKFold over the 100 FD001 training engines with five seeded cutoffs per validation engine (true RUL 5–200, 100 cutoffs per fold, 24,000 candidate-level predictions). The official test and `RUL_FD001.txt` were not used. Decisions: [ADR 006](DECISIONS.md).

Mean over 15 folds (RMSE in cycles, ± standard deviation across folds). Overall ranking uses all RUL up to 200, so models trained on the 125-cap target pay a bias for RUL above 125.

| Candidate | RMSE | MAE | Mean rank |
| --- | ---: | ---: | ---: |
| XGBoost temporal piecewise | 30.08 ± 2.11 | 22.49 | 3.8 |
| XGBoost snapshot linear | 30.40 ± 2.67 | 23.31 | 4.2 |
| Random Forest snapshot linear | 30.57 ± 2.80 | 23.21 | 4.9 |
| Linear Regression temporal piecewise | 32.51 ± 2.02 | 25.38 | 8.6 |
| Dummy | 54.17–55.15 | 46.1–47.2 | 13.9–15.1 |

Findings: tree models beat Linear Regression in every ranking and agree with the official-test order, which the Day 1 single split missed. The top three RMSEs differ by less than one fold standard deviation, so they are not separable. Linear Regression's Day 1 win was a small-sample artifact. For the piecewise temporal models, XGBoost has MAE 4.6 cycles at true RUL below 25 and 13.1 at 25–50, but an error of about 53 and bias of −53 above 150, which is the cap effect. Pooled band errors are in `cv_bands.csv`. Fold results share engines across repeats, so standard deviations understate uncertainty.

Limits: one subset, simulated data, and a 5–200 range that is not the test distribution. Day 1 test results remain historical.

## Day 2 · Benchmark card · 2026-12-11

`python scripts/evaluate_cv.py --subset FD001 --card-only` builds `artifacts/metrics/FD001/benchmark_card.{json,md}` from the saved CV predictions (no refit, official test untouched). The CV run also writes it automatically. Selection now uses only cutoffs with true RUL ≤ 150 (`protocol.selection_max_rul`, ADR 006 addendum): 1,215 of 1,500 cutoffs. The 285 cutoffs above 150 are reported as a separate band.

| # | Candidate | RMSE (mean ± std over 15 folds) | 95% engine-bootstrap CI | First places | ΔRMSE vs best [CI] |
| ---: | --- | ---: | --- | ---: | --- |
| 1 | XGBoost temporal piecewise | 19.58 ± 1.72 | [18.40, 20.95] | 12 | — |
| 2 | Random Forest temporal piecewise | 20.50 ± 1.84 | [19.13, 22.03] | 2 | +0.94 [+0.49, +1.39] |
| 3 | XGBoost snapshot piecewise | 21.24 ± 1.89 | [19.68, 23.05] | 0 | +1.69 [+0.84, +2.49] |
| 4 | Random Forest snapshot piecewise | 21.32 ± 1.93 | [19.75, 23.15] | 1 | +1.77 [+0.90, +2.58] |
| 5 | Linear Regression temporal piecewise | 22.34 ± 1.50 | [21.19, 23.62] | 0 | +2.74 [+1.87, +3.70] |

- **Did the ranking change?** The winner is the same (XGBoost temporal piecewise), but the order below it changed. Under the old all-RUL rule, XGBoost and Random Forest on snapshot features with the linear target were ranks 2–3. Now all six piecewise candidates come first and the tree models with the linear target fall to ranks 7–10 (RMSE about 29.5). The 150+ band, where 125-capped models pay a bias of about −54 cycles, no longer drives the order.
- **Day 1 contradiction (validation picks Linear Regression, test picks XGBoost):** no longer present in CV. Linear Regression temporal piecewise ranks 5th, 2.74 cycles behind XGBoost with an interval of [1.87, 3.70]. Its Day 1 validation win was a small-sample artifact. The official test was not used to reach this.
- **Indistinguishable from the best:** none of the 15 other candidates. Every paired engine-level interval excludes 0, but the closest, Random Forest temporal piecewise, is only 0.94 cycles behind. The intervals reflect resampling of 100 engines, not refit variance, and folds share engines across repeats, so treat the margin among the top four as small. Ranking is stable: mean Kendall tau 0.883 across 105 fold pairs, and XGBoost temporal piecewise was first in 12 of 15 folds.
- Limits: one subset, simulated data, ≤150 threshold taken from the published test label range (max 145), and the two Dummy variants are exact duplicates across feature modes.

## Day 2 · Windowed deep pipeline · 2026-12-11

The `dl` extra, `aeropredict.deep`, and `--models`/`--quick` in `evaluate_cv.py` are in place (ADR 007). A validation MLP over 30-cycle windows ran with `--models mlp --quick` (1 repeat × 5 folds, 10 s per fold, 73 s total on CPU; 20–39 epochs per fold, best epoch 14–33) and was merged into `cv_predictions` next to the unchanged baselines. The official test was not used.

On the five folds all candidates share (repeat 0), the MLP has main RMSE 17.57 ± 0.92 (CI [16.21, 18.92]) against 19.59 for XGBoost temporal piecewise, and ΔRMSE of +2.04 [+0.68, +3.38] for XGBoost. This only shows the pipeline runs end to end. It is a single repeat, untuned, and the paired interval covers engine sampling only. Run without `--quick` before drawing conclusions. In the 150+ band the MLP has bias −54 like the other 125-capped models.

## Day 2 · Sequence models · 2026-12-11

LSTM, GRU, and CNN have fixed, untuned hyperparameters (ADR 007 addenda). All four deep models ran with the full protocol (5 folds × 3 repeats, 15 folds, same cutoffs as the baselines) and speed-only settings (`train_window_stride` 2, 10 threads, batch 256) chosen before seeing scores. The official test was not used. The benchmark card shows 15 common folds again.

| Model | Parameters | Total fit time (15 folds) | Mean per fold | Epochs / best epoch (mean) |
| --- | ---: | ---: | ---: | ---: |
| MLP | 30,977 | 18 s | 1.2 s | 26.5 / 20.9 |
| CNN | 33,665 | 116 s | 7.7 s | 20.5 / 14.5 |
| LSTM | 54,081 | 902 s | 60 s | 32.5 / 27.2 |
| GRU | 40,577 | 2,848 s | 190 s | 30.7 / 24.8 |

GRU took about 48 minutes against a 24-minute projection from its quick run; fold times vary by 2–4× with machine load, so treat timings as rough. Training itself measured about 3.5 s per epoch for LSTM when the machine was idle.

| # | Candidate | Main RMSE (± std) | 95% CI | First places | ΔRMSE vs best [CI] |
| ---: | --- | ---: | --- | ---: | --- |
| 1 | GRU window piecewise | 17.33 ± 1.53 | [16.59, 18.19] | 5 | — |
| 2 | LSTM window piecewise | 17.92 ± 1.10 | [16.98, 18.97] | 6 | +0.55 [0.00, +1.12] |
| 3 | MLP window piecewise | 18.43 ± 1.61 | [17.63, 19.36] | 3 | +1.08 [+0.49, +1.69] |
| 4 | XGBoost temporal piecewise | 19.58 ± 1.72 | [18.40, 20.95] | 1 | +2.26 [+1.27, +3.21] |
| 5 | Random Forest temporal piecewise | 20.50 ± 1.84 | [19.13, 22.03] | 0 | +3.20 [+2.10, +4.29] |

- **Where the deep models stand.** GRU, LSTM, and MLP are the top three, ahead of the best tree model (XGBoost temporal piecewise) by 2.26, 1.66, and 1.15 cycles. GRU has the best mean RMSE and mean rank (1.87), but LSTM wins more folds (6 vs 5) and the GRU–LSTM interval only just excludes 0 (the lower bound is about 0), so GRU and LSTM should be treated as essentially tied. Mean Kendall tau across folds is 0.873. CNN is 10th at 26.10, below the Random Forest and Linear Regression piecewise models.
- **Short RUL bands.** Yes, the recurrent models beat the trees there. 0–30: LSTM 5.4, GRU 5.5, MLP 5.5 versus XGBoost 8.3. 30–80: GRU 17.2, LSTM 17.6, MLP 17.9 versus XGBoost 21.3. In 80–150 the gap is small (GRU 20.1, LSTM 20.8, XGBoost 21.3). The MLP is as good as the recurrent models in the two short bands, so those gains do not need recurrence. In the 150+ band all 125-capped models are still biased by about −54.
- **MLP quick result not preserved as such.** The earlier MLP numbers (17.57 on repeat 0, 16.92 over 15 folds, first in all 15) used stride 1. With the speed settings it scores 18.43 over 15 folds and is third, so about 1.5 cycles of that earlier advantage was the extra training windows or run-to-run differences; the pre-change 16.92 is not comparable. It still beats the best tree model, by 1.15 cycles.
- **Caveats.** Hyperparameters are untuned for every model, including the trees. The paired intervals reflect engine sampling, not refit variance, and each model ran with one seed per fold. CNN's poor result may reflect its fixed design rather than the architecture class.

## Day 2 · Complete · 2026-12-11

- **Selection** (ADR 008, committed before test scoring): GRU window piecewise, CV main RMSE 17.33. No candidate was equal to it by the paired-interval rule. LSTM was close (interval [+0.003, +1.12]).
- **Official test** (100 endpoints, three seeds for deep models, seed means, fixed epochs from the median CV best epoch): GRU 15.19 RMSE (PHM 381), LSTM 14.56, MLP 15.09, XGBoost 15.58, RF 17.34, Linear 19.87, CNN 20.40. Linear, RF, and XGBoost match Day 1 exactly. Seed spread of the GRU is 15.28-15.83. LSTM and MLP beat the selected GRU on test RMSE and XGBoost beats it on PHM; recorded as observations, the selection stays. Tables are in the README.
- **CV vs test:** Spearman 0.89 across families. Test RMSE is 2-4 cycles lower than CV everywhere. The top four models differ by 1.0 cycle on test, which 100 engines cannot separate.
- **Error by band (GRU, test):** 0-30: 3.2, 30-80: 19.8, 80-150: 16.5. The 30-80 band is the weakest, and there the MLP (16.7) and XGBoost (17.4) did better on test.
- **Bundle:** `artifacts/models/FD001/day2_selected.pt` (3 GRU seeds, sensors, scaling, window, versions). The reloaded bundle matched fitted-model predictions on all 100 test engines to 1e-5 cycles (float32). The Day 1 bundle is untouched.
- **Process incident.** The first official-test run stopped at a bundle reload check (float32 difference of 1e-5 against a 1e-6 tolerance) before any result was written. The second run wrote results with misaligned rows (a code bug: the label merge reset the index), which I saw, rejected as invalid because baseline RMSEs disagreed with Day 1 (XGBoost 64 vs 15.58), and moved to `rejected_misaligned_run/`. After fixing the row selection and adding an alignment assertion, the third run is the reported one. The selection was not influenced: it was frozen earlier and unchanged. The test was nevertheless scored three times with the same frozen models.
- **Open questions:** Why the CNN trails (receptive field, BatchNorm over padded positions, no tuning). Whether stride 2 cost the MLP accuracy. Whether the deep advantage in short bands survives tuning of the trees. Whether conclusions transfer beyond FD001 (single regime, simulated data). Test RMSE lower than CV deserves a check of the cutoff distribution difference.

## Day 3 · CNN diagnosis · 2026-12-12

Branch `fix/day3-cnn-diagnosis`, [ADR 009](DECISIONS.md). The official test was not opened and the Day 2 selection (GRU) is unchanged.

- **Hypotheses.** Axis order (Conv1d input is (batch, sensors, time)), masked pooling (padded values change the output by 0.0 cycles), train/eval inconsistency (eval predictions repeat exactly), and too-early stopping (40 epochs without stopping gives 32.6 against 33.4 fold RMSE) were eliminated. BatchNorm statistics over padded steps was confirmed as a real but small defect: 7% of training steps are padding, shifting BN means by about 0.04 std in typical batches.
- **Fix.** `cnn_v2` computes BatchNorm over real steps only, with every hyperparameter of `cnn` unchanged. Full protocol, 15 folds: main RMSE 25.96 ± 1.74 against 26.10 ± 1.84 for `cnn` (10th and 11th of 17). The gap to GRU (17.33) is not closed.
- **Reading.** The CNN fits training windows best (RMSE 6.0 cycles) and held-out engines worst (21.4, against 15.7 MLP and 11.7 LSTM in the diagnosis fold). It predicts too late near failure (bias +16.7 at RUL 25–50) and too early far from it. No further implementation defect was found. Pooling, depth, regularisation, and tuning are Day 6 questions.
- **Limits.** Mechanism checks use one fold and one seed; `cnn_v2` has one seed per fold.

## Day 3 · Transformer baselines · 2026-12-12

[ADR 010](DECISIONS.md). Observation only: the GRU selection (ADR 008) and the official test are untouched. Full protocol, 15 folds.

- **transformer** (70,081 parameters): main RMSE (true RUL ≤ 150) 20.49 ± 1.65, **5th of 22**, level with Random Forest temporal (20.50) and behind GRU 17.33, LSTM 17.92, MLP 18.43, XGBoost 19.58. ΔRMSE vs best +3.18 [+2.45, +3.90].
- **patchtst** (69,057 parameters, 9 patches): full run done on 2026-12-13, see below. Main RMSE **18.85 ± 1.98**, **4th**, ΔRMSE vs GRU +1.55 [+0.96, +2.13]; 499 s per fold (7,479 s in total).
- **RUL bands** (RMSE / bias in cycles, true RUL ≤ 150):

| Band | GRU | MLP | transformer |
| --- | ---: | ---: | ---: |
| 0–30 | 5.5 / +1.3 | 5.5 / +1.2 | 8.8 / +2.7 |
| 30–80 | 17.2 / +8.7 | 17.9 / +8.2 | 22.2 / +11.6 |
| 80–150 | 20.1 / −8.2 | 21.6 / −8.6 | 22.3 / −7.6 |

  The transformer loses mostly near failure: it predicts late in the two lower bands and about as early as the others in the top one.
- **Training versus early-stopping error** (fold 0, eval mode, cycles): transformer 10.3 → 15.8 (gap 5.5), MLP 9.7 → 15.7 (6.1), GRU 12.6 → 13.3 (0.7), CNN 6.0 → 21.4 (15.4, ADR 009). So the transformer has a moderate generalisation gap like the MLP and none of the CNN's overfitting; it also has a smooth curve (mean epoch jump 0.78 cycles, CNN 2.6). It stops early (17.6 epochs on average, best 11.6, against 30.7 / 24.8 for the GRU) and is not as accurate on training windows as on the recurrent ones, which suggests slow learning under shared settings rather than memorisation. One fold and one seed.
- **Training time**: transformer 61 s per fold, 918 s in total (GRU 2,848 s, LSTM 902 s, MLP 18 s). PatchTST 499 s per fold on average, 7,479 s in total.

## Day 3 · PatchTST full run · 2026-12-13

[ADR 010 addendum](DECISIONS.md). `evaluate_cv.py --subset FD001 --models patchtst` ran all 15 folds with the unchanged ADR 010 settings; the official test was not used and the GRU selection stands.

| Rank | Model | Main RMSE | ΔRMSE vs GRU [CI] |
| ---: | --- | ---: | --- |
| 1 | GRU | 17.33 ± 1.53 | — |
| 2 | LSTM | 17.92 ± 1.10 | +0.55 [0.00, +1.12] |
| 3 | MLP | 18.43 ± 1.61 | +1.08 [+0.49, +1.69] |
| 4 | **PatchTST** | **18.85 ± 1.98** | **+1.55 [+0.96, +2.13]** |
| 5 | XGBoost temporal piecewise | 19.58 ± 1.72 | +2.26 [+1.27, +3.21] |
| 6 | Transformer | 20.49 ± 1.65 | +3.18 [+2.45, +3.90] |

- **Bands** (RMSE / bias): 0-30: 9.5 / +2.3, 30-80: 19.8 / +10.7, 80-150: 20.7 / −6.8 (GRU 5.5, 17.2, 20.1). It trails the GRU mostly near failure and ties it in 80-150.
- **Memorisation**: train 10.8 against early-stopping 14.2 cycles (gap 3.4; GRU 0.7, Transformer 5.5, CNN 15.4). Mild overfitting, smooth curve, 33.5 epochs on average, so it does not stop early like the Transformer.
- **Why slow**: 499 s per fold against 61 s (Transformer) and 190 s (GRU). The channel-independent design turns each window into 15 sequences of 9 patches (about 15 times more series per batch) and it also trains about twice as many epochs as the Transformer.
- **Limits**: one seed per fold, untuned, paired interval against the MLP and XGBoost not computed.

## Day 3 · Conformal prediction intervals · 2026-12-12

[ADR 011](DECISIONS.md), written before any code. `evaluation/conformal.py` implements cross-conformal intervals from the saved OOF predictions (no refit): calibration residuals come from the other folds of the same repeat, each engine has equal weight, and quantiles use the (n+1) finite-sample rule. Methods: M1 symmetric, M2 asymmetric, M3 Mondrian (buckets of the predicted RUL: 0–40, 40–80, 80–125, 125+). `python scripts/evaluate_conformal.py` writes `conformal_cv.{json,md}` and `conformal_selection.json`.

- **CV, GRU (15 folds, true RUL ≤ 150)**: M1 coverage 80.8% / 90.8% at the 80% / 90% levels, width 44.4 / 58.3, dangerous side 8.4% / 3.6%. M2: 82.0% / 91.7%, widths 46.0 / 61.3. M3: 86.0% / 94.8% (over-covers, ineligible). **M1 symmetric was selected** by the pre-set rule (coverage within ±2 points at both levels, then the narrowest 0–80 width). LSTM, MLP, and XGBoost reach the same coverage with wider intervals (90% widths 60.4, 61.8, 65.0 against 58.3 for GRU).
- **Official test (once, GRU, M1)**: coverage 85.0% at 80% and 91.0% at 90%, widths 44.2 and 56.7, dangerous side 7.0% and 4.0%. The 30–80 band is under-covered (80.0% at 90%) and holds every dangerous-side miss at 90%. Near failure (RUL below 30) the mean width is still 47 cycles.
- **Use**: `load_deep_bundle(...).predict_interval(observations, level)` reads `day2_selected_conformal.json` next to the bundle. Figures: `generate_figures.py --stage conformal`.
- **Limits**: calibration comes from fold models while the test uses the final three-seed model, OOF cutoffs differ in distribution from the test, 100 test engines give about ±3 points of coverage uncertainty, and coverage is marginal, not per band.

## Day 3 · FD001 to FD003 transfer · 2026-12-12

[ADR 012](DECISIONS.md), written before any code. Models fitted on FD001 (Day 2 settings, sensor selection and scaling unchanged) were scored on the FD003 training engines at the protocol cutoffs and compared with in-domain FD003 CV on the same cutoffs. The FD003 official test was not used. Outputs are in `artifacts/metrics/FD003/` (`transfer_card.{json,md}`, `transfer_predictions.csv`).

| Family | In-domain RMSE | Transfer RMSE | Penalty [95% CI] |
| --- | ---: | ---: | --- |
| XGBoost temporal | 18.62 | 26.40 | +7.68 [+4.99, +10.38] |
| MLP | 18.91 | 95.55 | +77.67 [+60.09, +96.06] |
| GRU | 17.84 | 35.24 | +17.37 [+13.08, +21.16] |
| LSTM | 18.49 | 36.43 | +17.96 [+13.84, +21.70] |

- **Dangerous direction**: under transfer all models predict failure too late near the end of life (bias at true RUL 0-30: XGBoost +15, GRU +33, LSTM +33, MLP +77 cycles; in-domain +1 to +2).
- **Inferred clusters** (exploratory, silhouette 0.39, not fault types): the 57 engines of cluster A transfer without loss (penalties about 0); the 43 longer-lived engines of cluster B carry the loss (GRU +35.1, XGBoost +19.7).
- **Sensor shift**: sensors 6, 7, 12, 15, 20, 21 move by 1 to 10 FD001 standard deviations (sensor 6 is near-constant in FD001). Neutralising sensor 6 alone does not repair the transfer.
- **Conformal shift** (FD001 M1, GRU): 80% and 90% intervals cover 61.0% and 69.2%, with 27.7% and 24.2% of cutoffs below the lower bound. The guarantee does not hold under this shift.
- **Time**: in-domain FD003 full CV fitted LSTM 1,352 s, GRU 1,154 s, MLP 25 s; transfer 266 s.
- **Limits**: one source/target pair, simulated data, fold models with fewer engines than the transfer models (penalty probably understated), exploratory clusters. Figures: `generate_figures.py --subset FD003 --stage transfer`.

## Day 3 · Zero-shot foundation models · 2026-12-12

[ADR 013](DECISIONS.md), written and pushed before any code. Chronos-2 (uni and with covariates), TimesFM 2.5, and Moirai 2.0 small forecast a per-fold linear health index and RUL is the first step at which the median forecast reaches the median end-of-life HI of the fitting engines; a straight-line extrapolation is the reference. Full protocol (15 folds), no fine-tuning, official test unopened. Outputs: `zeroshot_report.json`, `benchmark_card.{json,md}`, `figures/FD001/zeroshot_examples.png`.

| Candidate | Main RMSE (± std) | Rank of 27 | Predicted at 200 | Bias | Full-run time |
| --- | ---: | ---: | ---: | ---: | ---: |
| zs_hi_linear | 75.97 ± 2.85 | 23 | 48% | +64 | 0.1 s |
| zs_chronos2_cov | 97.54 ± 3.37 | 24 | 72% | +86 | 531 s |
| zs_chronos2_uni | 104.25 ± 3.59 | 25 | 78% | +93 | 47 s |
| zs_moirai2 | 116.44 ± 3.43 | 26 | 90% | +107 | 207 s |
| zs_timesfm25 | 120.03 ± 2.68 | 27 | 92% | +111 | 132 s |

- **Do they beat the straight line? No.** All four are 21.6 to 44.1 cycles worse than `zs_hi_linear` (intervals do not overlap) and all are worse than the Dummy baseline (43.13). GRU 17.33, LSTM 17.92, MLP 18.43, and XGBoost 19.58 hold ranks 1 to 4. Covariates help Chronos-2 by 6.7 cycles.
- **By RUL band** (RMSE / bias, 0-30 and 30-80): `hi_linear` 17.2 / +10.7 and 83.6 / +70.2; Chronos-2 cov 48.9 / +25.9 and 125.1 / +115.6; TimesFM 139.0 / +112.1 and 145.7 / +144.7. At 80-150 all five are 83 to 89 (bias +80 to +87). In the 150+ band the foundation models (31.6) beat `hi_linear` (42.1) only because predicting 200 is nearly right there.
- **HI quality (no forecast).** The smoothed HI crosses the threshold before failure in 50.3% of fitting and 50.0% of validation engines (by construction of a median threshold); when it does, it crosses 4.4 cycles early on average (10th to 90th percentile 8 to 0). A diagnostic ceiling that reads RUL from the engine's own true future HI gives RMSE 93.4 (51.4% never cross). The HI follows the end of life, but the threshold rule caps every forecaster, so this experiment cannot say how good the foundation models are with a better HI.
- **Intervals.** The approximate 80% bands cover 5.4 to 7.7% of true RUL (≤150) with widths 27 to 41 cycles, and 92 to 94% of true RULs fall below the lower bound. ADR 011's GRU M1 conformal 80% interval covers 80.8% with width 44.4 and 8.4% below the lower bound. Quantile-path crossings are not a calibrated first-passage distribution.
- **Setup and time.** All three packages installed (about 4, 3, and 10 minutes) after resolving a pin conflict: `uni2ts` pins `torch<2.5`, `numpy~=1.26`, and an old pandas, which broke Chronos-2 and the project; reinstalling newer versions fixed it and left `pip check` warnings. Weights downloaded without a token (2.5 to 5.4 minutes each). `--quick` took 27, 55, 79, and 192 s, so every full run ran under the 45-minute rule. Model cards do not mention C-MAPSS but also do not list every pretraining series, so contamination is unverified. Short context (fewer than 10 cycles) affects only 10 of 1,215 cutoffs.
- **Limits.** One subset, simulated data, one HI and threshold fixed in advance, one run per model, Moirai outside its declared dependency versions.

## Day 3 · Zero-shot v2 · 2026-12-13

[ADR 014](DECISIONS.md), written and pushed before any code. A separate labelled experiment motivated by ADR 013 (whose results are unchanged): the only change is the failure threshold, now the 90th percentile of the fitting engines' end-of-life smoothed HI instead of the median. Same HI, horizon 200, models, protocol (15 folds), official test unopened.

| Candidate | v2 RMSE | v1 RMSE | Rank of 32 |
| --- | ---: | ---: | ---: |
| zs2_hi_linear | 71.19 ± 2.94 | 75.97 | 23 |
| zs2_chronos2_cov | 95.20 ± 3.35 | 97.54 | 25 |
| zs2_chronos2_uni | 100.66 ± 3.22 | 104.25 | 27 |
| zs2_moirai2 | 112.56 ± 4.03 | 116.44 | 29 |
| zs2_timesfm25 | 116.96 ± 2.68 | 120.03 | 31 |

- **Threshold effect**: 91.0% of fitting engines now cross before failure (50.3% in v1), on average 6.5 cycles early. The ceiling test (RUL from the true future HI) falls from RMSE 93.4 to **42.7** (10.5% never cross, bias +7.3).
- **Still no win**: foundation models gain only 2.3 to 4.8 cycles and remain 24 to 46 cycles behind the straight line and below the Dummy baseline (43.13); they predict late in every band and 70 to 90% of their cutoffs still read RUL 200. Intervals cover 8.8 to 11.2% instead of 80%.
- **Limits**: one subset, one percentile fixed in advance, one run per model; the linear HI plus first-passage rule caps even a perfect forecaster at about the Dummy level.

## Day 3 · Operating-condition normalization (FD002, FD004) · 2026-12-13

[ADR 015](DECISIONS.md), written before any code. KMeans (k = 6, fitting engines only) infers the flight condition from the three settings; each sensor is z-scored within its condition before the constant-sensor filter. It recovered the six documented conditions exactly. Official tests closed. One float-noise bug in the zero-spread rule was found from a numerical failure and fixed before any reported result (all normalized runs repeated).

| Subset | Family | Raw RMSE | Normalized RMSE | Paired difference [95% CI] |
| --- | --- | ---: | ---: | --- |
| FD002 | XGBoost temporal piecewise | 22.15 | 20.49 | −1.66 [−2.04, −1.29] |
| FD002 | MLP | 25.85 | 21.04 | −4.81 [−5.56, −3.98] |
| FD004 | XGBoost temporal piecewise | 22.86 | 21.06 | −1.79 [−2.19, −1.42] |
| FD004 | MLP | 26.20 | 20.16 | −6.04 [−7.00, −5.08] |

- **GRU (normalized only)**: 19.72 ± 0.84 on FD002 and 19.84 ± 1.24 on FD004, 1st in both cards; FD004 MLP (+0.28 [−0.18, +0.75]) is not separable from it.
- **Difficulty**: after normalization the models are 0.8 to 2.6 cycles worse than on FD001 (raw: up to 7.7 for the MLP). Normalization helped in all ten paired comparisons, most for the MLP and near failure (MLP 0-30 RMSE 20.1 to 6.8 on FD002).
- **Run**: nothing skipped; XGBoost about 4 minutes per variant, MLP about 1 minute, GRU 20 and 55 minutes. Code: `features/operating_conditions.py`, `evaluate_cv.py --operating-conditions normalized`, `scripts/evaluate_opnorm_report.py`.

## Day 3 · Complete · 2026-12-13

The CNN padding correction left its FD001 CV RMSE at 25.96 cycles, and the completed PatchTST ranked fourth at 18.85 cycles. GRU M1 intervals reached 91.0% coverage at the nominal 90% level on the recorded FD001 test, while FD001-to-FD003 transfer increased RMSE by 7.68–77.67 cycles across the four models. [ADR 009](DECISIONS.md#adr-009--cnn-diagnosis), [ADR 010](DECISIONS.md#adr-010--transformer-baselines), [ADR 011](DECISIONS.md#adr-011--conformal-prediction-intervals), [ADR 012](DECISIONS.md#adr-012--fd001-to-fd003-transfer).

Zero-shot v2 reduced the health-index oracle RMSE from 93.4 to 42.7 cycles and the straight-line baseline still led the foundation models, while operating-condition normalization improved all ten paired FD002 and FD004 comparisons. [ADR 013](DECISIONS.md#adr-013--zero-shot-foundation-models-via-a-health-index), [ADR 014](DECISIONS.md#adr-014--zero-shot-v2-pre-registered-threshold-change), [ADR 015](DECISIONS.md#adr-015--operating-condition-normalization-for-fd002-and-fd004).

## Day 4 · Conformal intervals v2 · 2026-12-13

[ADR 016](DECISIONS.md), pre-registered and pushed before the code. New methods in `evaluation/conformal.py`: M3b (equal-mass Mondrian, four buckets from calibration predictions), M4 (normalized score `|r| / (pred + 10)`), and M4a (its asymmetric form); M1 to M3 are unchanged. `python scripts/evaluate_conformal.py` also writes `conformal_v2_cv.{json,md}` and `conformal_v2_selection.json`. A new [test ledger](TEST_LEDGER.md) lists every official-test opening (six so far, FD001 only).

- **CV, GRU, 90% level (15 folds)**: M1 covers 90.8% with width 58.3 and 47.6 cycles at RUL 0–30; M3b over-covers (97.6%, ineligible); **M4** covers 90.7% with width 54.6 and **17.6** at RUL 0–30 (63% narrower), dangerous side 2.8% against 3.6%; M4a is close (91.7%, 18.5, danger 4.4%). M4 was selected by the pre-set rule. Cost: wider intervals for long-lived engines (RUL 80–150: 73.5 against 60.7).
- **Official test (once, GRU, M4)**: coverage 92.0% at 90% and 84.0% at 80%, widths 53.9 and 43.1, dangerous side 2.0% and 5.0%. RUL below 30: width 17.4 against 47.3 and still 100% covered. The 30–80 band is under-covered (75.0% at 90%, 60.0% at 80%, 20 engines), a little worse than M1 (80.0%, 70.0%).
- **Use**: `predict_interval` now defaults to the method in the calibration JSON (`m4_normalized`) and takes `method="m1_symmetric"` to get the old behaviour. Figure: `generate_figures.py --stage conformal` adds `conformal_v2_by_band.png`.
- **Limits**: 100 test engines (about ±3 points of coverage uncertainty, one engine is 5 points in a 20-engine band), calibration from fold models, marginal not conditional coverage, `c` and bucket count not tuned.

## Day 4 · Anomaly detection · 2026-12-13

[ADR 017](DECISIONS.md), pre-registered and pushed before the code. `aeropredict.anomaly` has an Isolation Forest (200 trees, on last/mean/slope/std of each sensor over the W = 30 window) and a 450-64-8-64-450 autoencoder (reconstruction error), both on the GRU's windows and FD001 scaling. `python scripts/evaluate_anomaly.py` (about 3 minutes) writes `anomaly_health.{json,md}` and `anomaly_ood.{json,md}` to `artifacts/metrics/FD001/`; `generate_figures.py --stage anomaly` draws three figures. No official test was opened (no ledger row) and no RUL model was refitted.

- **Health score** (fitted on cycles 1 to 30, 100 validation engines, repeat 0 × 5 folds): Spearman with true RUL −0.70 (IF) and −0.50 (AE); monotonicity 0.67 and 0.54; every engine alarms, first alarm a median 48 and 23 cycles before failure; false alarm at RUL > 125 on cutoffs 0.0% and 1.2% (all cycles 0.5% and 2.0%); 10% and 7% of engines have a first alarm already above RUL 125.
- **OOD warning rate** (fitted on all windows, 99th-percentile threshold): S1 FD001 validation 0.2% (IF) and 1.4% (AE); S2-A FD003 cluster A 0.6% and 2.6%; S2-B cluster B 26.2% and 97.5%; S3 raw FD002 100% and 99.9%. The autoencoder flags cluster B at every age, the Isolation Forest mostly in the last 30 cycles.
- **Main question** (GRU transfer predictions on FD003, true RUL ≤ 150, 1,193 points): all points RMSE 35.3, bias +12.0, M4 90% coverage 74.3%. IF warns on 13%: warned RMSE 73.3 / bias +65.6 / coverage 8.3%, unwarned 24.9 / +3.8 / 84.3%. AE warns on 41%: warned 50.9 / +31.8 / 49.7%, unwarned 17.5 / −1.9 / 91.5%. Random removal of the same share changes nothing (RMSE 35.3).
- **Limits**: one source-target pair and one GRU; warnings are concurrent with the error, not an advance notice; clusters are exploratory; the AE's selective prediction is mostly "refuse cluster B"; the health score saturates at 1.0 near failure; one seed; in-sample thresholds.

## Day 4 · Sensor fault robustness · 2026-12-13

[ADR 018](DECISIONS.md), pre-registered and pushed before the code. Five faults (freeze, zero, 3σ noise, drift of 0.05σ per cycle, ×1.05 scale) are injected into the raw window for its last 15 cycles, one of the 15 GRU sensors at a time and the three pairs among sensors 14, 11, and 4 (GRU permutation importance; the Day 1 ranking 2, 4, 21 belongs to the Linear Regression winner). Repeat-0 fold models were reproduced exactly with the Day 2 settings (max difference 0.0 cycles) and never trained on faults. 400 scored cutoffs (5 skipped, cycle below 15). `python scripts/evaluate_sensor_faults.py --stage importance` (88 minutes, over the 60-minute budget) and `--stage faults --models xgboost gru` (4 minutes); `generate_figures.py --stage faults`.

- **Models run: GRU and XGBoost.** The reproduction exceeded the budget, so LSTM and MLP were skipped by the pre-registered rule (an implementation error trained the LSTM before the stop; fixed and tested, the result is cached but not used).
- **Sensitivity**: GRU RMSE increase (mean over sensors) zero +43.5 (bias +36.8, late), scale +37.9, noise +3.6, drift +0.9, freeze +0.6; XGBoost at most +2.8 in any cell. Worst cell: zero on sensors 11 and 4 (GRU +79.8, bias +87.8). The GRU's M4 90% interval covers 40.8% under zero (49.4% of truths below the lower bound) and 27.7% under scale (clean 90.8%).
- **Warnings**: autoencoder 100% on zero and scale, 17.5% on 3σ noise (86% on pairs); Isolation Forest 0.1 to 0.5% on everything; both miss freeze (0.6%) and drift (0.7%). Rule checks: freeze 93.4% (repeat check off for sensor 6), zero 100%, scale 100%, noise 98.5%, drift 7.3%; clean false alarm 0.5% (detectors 0.8%).
- **Silent dangerous faults** (late by 10 cycles or more, warned in under 50%): none for IF or AE (20 late cells, all GRU zero or scale, all caught by the autoencoder); all 20 are silent for the Isolation Forest alone. Conditional on fault sizes that make the harmful faults huge in σ units.
- **Limits**: two models, one seed per fold, about 400 points per scenario, fixed fault sizes (small calibration errors and long drifts untested), detection at the cutoff only, FD001 only. No official test was opened (no ledger row).

## Day 4 · Engine-specific labels · 2026-12-13

[ADR 019](DECISIONS.md), pre-registered and pushed before the code. Question: if each training engine's RUL cap is set at its own degradation onset instead of 125, does the held-out estimate improve? `aeropredict.anomaly.onset` fits the ADR 017 Isolation Forest on cycles 1 to 30 of a fold's fitting engines, scores their full history, and takes the first run of 5 consecutive scores above the 99th percentile as onset. The cap is the true RUL at onset clipped to [80, 200] (125 without an alarm); the label is `min(true RUL, cap)`. `evaluate_cv.py --label-cap onset` (default `fixed`, unchanged) retrains XGBoost temporal, MLP, and GRU with the Day 2 settings, folds, cutoffs, and seeds; onset uses only each fold's fitting engines, and evaluation stays on the raw true RUL. No official test was opened (no ledger row) and the GRU selection (ADR 008) is unchanged.

- **Pre-analysis (before training).** 98.3% of the 1,200 (fold, engine) caps are clipped to 80, none of the engines is without an alarm, 11 (0.9%) are clipped to 200 (alarms in the first cycles), and the median onset RUL is 41 (ADR 017's lead time: 42). So the experiment is close to "uniform cap 80 against 125", not an individual-onset test; the settings stayed as registered.
- **Result.** Every family is clearly worse: XGBoost temporal 19.67 → 30.00 (+10.33 [+9.09, +11.52]), MLP 18.49 → 30.29 (+11.80 [+10.72, +12.81]), GRU 17.41 → 30.24 (+12.83 [+11.93, +13.70]), with no improvement in any of the 15 folds. The onset candidates rank 18th to 20th in the card.
- **Bands.** Gain only in 30–80 (−8.4, −6.8, −6.1 cycles; late bias roughly halved, for example GRU +8.7 → +4.0). 0–30 is equal for XGBoost and MLP and worse for the GRU (+2.4 [+1.3, +3.6]). 80–150 is about 20 cycles worse (bias −8 → −37) and the 150+ band about 35 worse.
- **GRU M4 intervals in CV.** Overall coverage stays on target (91.0% at 90%, 80.5% at 80%) but the width grows from 54.6 to 92.5 cycles and the 0–30 width from 17.6 to 36.5; coverage is 100% in 0–30 and 30–80 and 81.5% in 80–150.
- **No "Day 6 re-selection candidate".** No family gains overall. Untested follow-ups (new ADRs): a uniform cap-80 control, a wider clip range, an earlier detector rule, and a smooth health-index onset.
- **Time.** Onset fit about 3 s per fold; XGBoost 4 min 16 s, MLP 2 min 20 s, GRU quick 715 s of fitting (36 minutes projected) and full 2,805 s (47 minutes, under the 60-minute rule). Figures: `generate_figures.py --stage onset`.
- **Limits.** One detector and threshold rule, one seed per fold, FD001 only, paired intervals reflect engine sampling, hyperparameters untuned.

## Day 4 · Maintenance decision simulator · 2026-12-14

[ADR 020](DECISIONS.md), pre-registered and pushed before the code. Question: what does a maintenance decision made from the RUL estimates cost, instead of how large the error is? `aeropredict.maintenance` simulates whole engine lives cycle by cycle. A policy sees only cycles 1 to `c` and returns a maintenance cycle, which the simulator moves to at least `c + 10` (planning time `L = 10`). Maintenance at or before the cycle before failure costs `C_p = 1`; otherwise the engine fails at its last cycle and costs `C_f = 10` (main; 2, 5, 20, 50 as sensitivity). Policies: P0 reactive, P1 fixed interval `T`, P2 estimate at most `tau`, P3 M4 lower bound at most `tau`, P4 = P3 with a fall-back to P1 after 5 consecutive autoencoder warnings, P5 oracle. `T` and `tau` are chosen by cross-fitting (a target fold's engines never enter its own selection or calibration; FD003 thresholds come from FD001 only). Predictions for every cycle are cached once (`maintenance_cycle_predictions.csv`); the simulation reads the cache. No official test was opened (no ledger row), the prediction stage reused cached RUL models and refitted the FD001 XGBoost transfer model, and the GRU selection (ADR 008) is unchanged.

- **S1, FD001 (100 engines, ratio 10, cost per cycle with 95% engine bootstrap).** P0 0.0485 (all fail), P1 0.0087 [0.0079, 0.0101] (1 failure, 81 cycles of wasted life), P2 0.0051 [0.0049, 0.0053], P3 0.0051 [0.0049, 0.0054], P4 0.0054 [0.0051, 0.0056], P5 oracle 0.0049. A model-based rule captures 99% of the oracle's savings with no failure; the fixed interval captures 91%. GRU and XGBoost are not separable in cost.
- **P3 is P2 re-parametrised** (derived in the ADR before any result): the M4 lower bound is increasing in the estimate, so `tau = 10` on it equals about 20 on the estimate (19.8 GRU, 21.7 XGBoost), and the selected P2 threshold is 20. P3 - P2 is +0.00003 [+0.00001, +0.00006]. A single threshold on this interval adds no information.
- **P4 is slightly worse than P3 in S1** (+0.00023 [+0.00009, +0.00041]): the autoencoder rule hands 8 of the 100 engines to the fixed schedule, against the ADR's "about equal".
- **S2, FD003 transfer (100 engines, thresholds from FD001).** P0 0.0405, P1 0.0080 (no failure, 122 cycles of wasted life, safe partly because every FD003 engine outlives FD001's shortest), **P2 and P3 0.0205 with 44 failures** (GRU; XGBoost 45): all 43 engines of inferred cluster B fail, plus 1 or 2 of cluster A. **P4 0.0062 [0.0059, 0.0066]** (GRU, 0 failures, 94% of savings; XGBoost 0.0068, 1 failure) because the warning hands all 43 cluster-B engines (and 4 of cluster A) to P1. On cluster B P4 equals P1 (0.0080 against the oracle's 0.0033).
- **Cost ratio.** In S1 only P1 changes (0.0074 at ratio 2 to 0.0118 at 50); the model policies stay at 0.0051. In S2 P2 and P3 grow from 0.0060 to 0.0934 (GRU), while P4 stays at about 0.0062 from ratio 5.
- **Expectations not met.** XGBoost does not lose less than the GRU in S2; savings captured rises with the ratio instead of falling (the denominator P0 grows linearly), so the cost per cycle, not the share, shows the effect.
- **Time and figures.** Per-cycle predictions 106 s (S1) and 72 s (S2), simulation with bootstraps about 65 s; nothing skipped. `generate_figures.py --stage maintenance` draws `maintenance_cost_s1`, `maintenance_ratio_curves`, `maintenance_timeline`, and `maintenance_failure_share`.
- **Limits.** 100 engines per scenario, one repeat and one seed per fold, thresholds fixed inside the bootstrap, `L = 10` not varied, stylised cost model (no spare-part or opportunity cost, no renewal), one source-target pair, simulated data.

## Day 4 · Complete · 2026-12-14

M4 became the GRU interval default. In the recorded FD001 test, nominal 90% coverage was 92.0% overall, with a mean width of 17.4 cycles at RUL 0–30 and 75.0% coverage at RUL 30–80. On FD003 training engines, the warning fallback cut simulated GRU failures from 44 to 0 at a 10-cycle planning time. The detectors caught the tested harmful zero and scale faults, while the slow-drift warning rate was 0.7% before rule checks. Engine-specific onset caps worsened overall RMSE for all three families. [ADR 016–020](DECISIONS.md#adr-016--conformal-intervals-v2-narrower-near-failure).

## Day 5 · SHAP explanations and faithfulness · 2026-12-14

[ADR 021](DECISIONS.md#adr-021--shap-explanations-and-their-faithfulness) explains 405 held-out FD001 training cutoffs with the saved repeat-0 XGBoost and GRU fold models. XGBoost uses exact TreeSHAP and the GRU uses expected gradients with 200 fitting windows per fold. `python scripts/evaluate_shap.py` writes local `shap_*` tables and reusable raw attribution arrays. `python scripts/generate_figures.py --subset FD001 --stage shap` draws five figures.

- **FD001.** The leading sensors are 4, 15, and 2 for XGBoost and 11, 14, and 4 for the GRU. The last five GRU steps account for 36.4% of absolute cell attribution. Mean fold-pair rank Spearman is 0.765 for XGBoost and 0.431 for the GRU.
- **Faithfulness.** At every registered k, deleting the top SHAP sensors changes predictions more than deleting random sensors. GRU global Spearman with ADR 018 permutation is 0.932. TreeSHAP's largest reconstruction gap is 0.000084 cycles. The GRU's mean absolute gap is 2.76 cycles and the maximum is 9.62.
- **FD003 shift.** At true RUL below 30, the GRU predicts an average of 81.28 cycles late in cluster B and 3.10 cycles late in A. Sensors 7, 12, 20, and 21 have the four largest positive signed attribution differences and all appear on ADR 012's shift list. The ADR 012 XGBoost transfer checkpoint was unavailable.
- **GRU faults.** Across 400 eligible cutoffs and 15 sensors, the injected sensor's attribution share rose by 51.3 percentage points under zeroing and 49.7 under 1.05× scale. It ranked first in 92.6% and 95.5% of fault instances, respectively. The result is conditional on the ADR 018 fault sizes.
- **Verification.** The reference commands took 33.8 minutes combined, including the cached resume for faults. Five figures regenerated, Ruff passed and pytest reported 239 passes and one optional skip. No official test set was opened and no model was refitted.

## Day 5 · Cost ranking and planning time · 2026-12-14

[ADR 022](DECISIONS.md#adr-022--cost-based-model-ranking-and-planning-time-sensitivity) compares simulated FD001 S1 maintenance costs for eight complete model families, with Dummy as a reference. The repeat-zero cycle cache adds the family estimates while preserving the ADR 020 columns. All completed families matched 500 saved validation cutoffs within 0.00003 cycles. The primary P2 ranking at L = 10 and failure ratio 10 was Random Forest (0.005093 per cycle), GRU (0.005095), XGBoost (0.005111), LSTM, MLP, Transformer, Linear Regression, and CNN v2. Random Forest's paired difference from GRU included zero, so there is no Day 6 reselection candidate. Rank Spearman was 0.571 with overall RMSE and 0.524 with 0–30 RMSE; the preregistered hypothesis was not supported. The cost spread increased with L, and the L = 20 and 30 rankings changed. PatchTST's first fold did not complete before the 85-minute reproduction/prediction window; it was skipped to preserve analysis time. Total prediction work was 5,102.5 seconds and simulation 15.9 seconds. Ruff passed, pytest reported 245 passes and one optional skip, and three figures were regenerated. The study uses simulated FD001 validation, one repeat and fixed-threshold engine bootstrap intervals. Day 2's GRU remains selected. No official test was opened.

Planning-time rank summary (P2, ratio 10):

| Lead time | First | GRU rank |
| --- | --- | ---: |
| L = 5 | XGBoost | 5 |
| L = 10 | Random Forest | 2 |
| L = 20 | LSTM | 2 |
| L = 30 | XGBoost | 5 |

## Day 5 · Maintenance decision explanations · 2026-12-14

[ADR 023](DECISIONS.md#adr-023--explaining-maintenance-decisions) was committed and pushed before code or analysis. The study writes version 1.0.0 JSONL and deterministic English and Turkish text for 200 FD001 P2 decisions (100 per model, no missing decisions or failures) and 47 FD003 GRU P4 fallbacks. FD003 XGBoost was skipped because the saved transfer checkpoint was unavailable. All 47 explained fallbacks show a shifted sensor and carry low confidence. FD001's mean between-model Jaccard is 0.303. The three-cycle means are 0.751 for GRU and 0.787 for XGBoost. Healthy-mean replacement delayed 100% of targeted decisions for both models, compared with 89.75% and 93.25% for random replacements.

Run `python scripts/explain_decisions.py` (76.5 s with the existing ADR 021 caches, 57.4 s with the ADR 023 cache populated) and `python scripts/generate_figures.py --subset FD001 --stage decision_explanations`. Four registered cases, all 247 decision records, eight Markdown cards and three figures were verified. The zero-reading diagnostic had no saved autoencoder replay score and reports that status as unavailable. The intervention measures local model sensitivity on simulated histories. Official tests stayed closed and no model was refitted.

## Day 5 · Complete · 2026-12-14

SHAP-targeted sensor replacement moved saved predictions more than random replacement in all six comparisons. The FD001 maintenance cost ranking varied with planning time, and no candidate met the primary cost-based reselection rule. The two models' decision sensor sets averaged 0.303 Jaccard, so the bilingual cards identify the evidence behind each model's estimate. Day 2's GRU remains the selected model. The local [reliability notebook](../notebooks/05_reliability_and_decisions.ipynb) summarizes saved Day 4–5 results, and the [Day 6 handoff](AGENT_HANDOFF.md#day-6-starting-point) lists inputs and commands. [ADR 021–023](DECISIONS.md#adr-021--shap-explanations-and-their-faithfulness).

## Day 6 · Local MLflow tracking and historical backfill · 2026-12-15

[ADR 024](DECISIONS.md#adr-024--mlflow-tracking-and-historical-backfill) was committed and pushed before implementation. Added the optional `mlops = ["mlflow>=2.16", "optuna>=4"]` dependency group, git-ignored local `mlflow.db` and `mlruns/`, implemented `src/aeropredict/tracking/` (`mlflow_utils.py`, `backfill.py`, `live.py`), added `scripts/backfill_mlflow.py`, and added opt-in `--mlflow` flags (default off) to `evaluate_cv.py`, `evaluate_conformal.py`, and `evaluate_cost_ranking.py`. No official test set was opened (no new [test ledger](TEST_LEDGER.md) row) and no model was trained or refitted.

- **Backfill summary.** `python scripts/backfill_mlflow.py` imported **18 experiments** and **139 runs** (18 parent + 121 child runs) from saved ADR 006–023 summaries under `artifacts/metrics/`, with `source=backfill`, `adr`, `subset`, `family`, `variant`, `protocol`, `official_test_opened` (matching `TEST_LEDGER.md`), and source file path + SHA-256 tags. Rerunning confirmed idempotency (`0` created, `139` reused).
- **Skipped (2).** `operating-conditions-fd002` and `operating-conditions-fd004` (ADR 015) were skipped because their local summary JSON files are absent in this checkout.
- **Verification.** All **9,626 backfilled metrics** matched their source files with `0` difference. `mlflow ui --backend-store-uri sqlite:///mlflow.db` loaded locally and displayed all 18 experiments and the 37 runs of `benchmark-card-fd001`. Ruff passed, and pytest passed 264 tests (1 optional Chronos skip).
- **Prior review note.** Clarified ADR 022's `L = 5` `XGBoost − GRU` interval as observational and updated README's cost finding to lead with the `L = 10` primary result.
