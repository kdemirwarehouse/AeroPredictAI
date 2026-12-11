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

LSTM, GRU, and CNN were added with fixed hyperparameters (ADR 007 addendum). Official test not used. Run status, because of the 30-minute rule:

| Model | Parameters | Fold time (mean) | Epochs / best epoch (mean) | Run |
| --- | ---: | ---: | ---: | --- |
| MLP | 30,977 | 15 s (227 s for 15 folds) | 29.3 / 23.7 | full, 5 folds × 3 repeats |
| CNN | 33,665 | 138 s | 22.8 / 16.8 | quick (690 s); full projected ~35 min, not run |
| LSTM | 54,081 | 465 s | 19.2 / 13.2 | quick (2,327 s); full projected ~116 min, not run |
| GRU | 40,577 | about 570 s (2 folds) | 18, 22 / 12, 16 | quick stopped after 2 folds; full projected ~143 min, not run |

Timings varied between folds (LSTM 214–728 s), so projections are rough. GRU has no rows in `cv_predictions`.

**Card.** It cannot show 15 common folds: LSTM and CNN cover only repeat 0, so the card compares everything on the 5 shared folds. A 15-fold comparison without LSTM and CNN is in the local `card_15folds/`.

- **MLP quick result held up.** Repeat 0 gives the same 17.57 main RMSE (training is deterministic). Over all 15 folds the MLP has 16.92 ± 1.22, CI [16.15, 17.74], first in 15 of 15 folds, and the closest baseline (XGBoost temporal piecewise, 19.58) trails by 2.70 [+1.60, +3.75]. Mean Kendall tau 0.897. The MLP's 2.7-cycle edge over the best tree model is therefore not an engine-sampling artifact, though intervals ignore refit variance and nothing was tuned for either side.
- **5-fold card (repeat 0):** MLP 17.57, LSTM 18.77 (Δ +1.19 [+0.24, +2.20]), XGBoost temporal piecewise 19.59 (+2.04 [+0.68, +3.38]), then Random Forest temporal piecewise 20.80. No candidate is indistinguishable from the best. The CNN is 9th at 25.44 (Δ +7.87 [+6.19, +9.59]), behind every piecewise tree and linear model, with a larger error in the short bands (0–30: 18.7).
- **Short RUL bands (5 folds, RMSE).** 0–30: MLP 4.4, LSTM 5.7, best tree 9.1 (XGBoost temporal piecewise) or 8.8 (XGBoost temporal linear). 30–80: MLP 18.0, LSTM 19.1, XGBoost 20.6. So the LSTM beats the trees in both short bands, but the MLP does better than the LSTM. The 150+ band is still won by linear-target models, since all 125-capped models have bias near −54 there.
- Limits: LSTM and CNN use a single repeat, no GRU result, untuned hyperparameters, and one subset.

