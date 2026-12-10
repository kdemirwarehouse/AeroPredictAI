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

Day 2 has no implementation in progress. Measure how rankings shift across grouped splits and cutoff policies. Evaluate error distributions by RUL range and compare operational normalization for FD002/FD004 inside training folds. Preserve the Day 1 official test comparison as a fixed historical benchmark. [Roadmap](ROADMAP.md).
