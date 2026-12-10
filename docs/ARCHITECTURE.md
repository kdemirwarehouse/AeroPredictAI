# Architecture

AeroPredict AI is a local Python benchmark for simulated engine prognostics. It has three normal entry points for data acquisition, audit, and modeling, plus a report generator. The package contains all reusable logic and can be imported from notebooks.

| Boundary | Responsibility |
| --- | --- |
| `configs` | Dataset locations and provenance, seeded splits, feature windows, estimator budgets |
| `aeropredict.data` | Verify archive bytes, parse canonical observations, audit quality, calculate RUL, and split whole engines |
| `aeropredict.features` | Fit sensor selection and produce causal snapshots or engine-local histories |
| `aeropredict.models` | Evaluate candidates, freeze choices, refit, score, and serialize |
| `aeropredict.evaluation` | Metrics, EDA, and figures from reproducible artifacts |
| `scripts` and `notebooks` | CLI entry points and an explanatory walkthrough of the same library |

## Data flow and ownership

The downloader verifies the original inner ZIP by SHA-256 and stages an allowlisted set of files before publishing them to `data/raw/cmapss`. Preparation writes validated observations to `data/interim/<subset>` and labeled supervised training and test endpoints to `data/processed/<subset>`. Training reads canonical raw training data and reconstructs its configured target and split, so stale prepared CSVs cannot alter an experiment. EDA analyzes the same fitting engine population used in model selection. Gold test labels are joined by the one-based engine ID after each official test endpoint is chosen.

Feature construction sorts by engine and cycle for temporal calculations, then restores the caller's row order. A lag crosses neither engine boundaries nor time direction. Trailing windows end at the prediction cycle. A slope is the rolling covariance of sensor and cycle divided by rolling cycle variance. Differences and lagged windows are undefined at initial cycles. Median imputation learns a fallback from the fitting data and scaling uses the same fitting rows.

## Evaluation protocol

Sixteen validation candidates combine four model families, two representations, and two training target definitions. Cycle number and operating settings are available in both representations. Pearson correlations, model rankings, and permutation comparisons use fitting or validation data as specified. Selection uses validation endpoint RMSE followed by PHM score and deterministic tie-breaks. Each selected family is refitted on every official training engine. Only then does the benchmark read NASA test observations and labels. Official results use one observation per engine. Every candidate is measured against uncapped RUL. Predictions share a zero lower bound.

With error $e = \hat{y} - y$, the NASA PHM total sums $\exp(e/10)-1$ for positive errors and $\exp(-e/13)-1$ otherwise. Positive error can delay maintenance past the true failure cycle, so its exponential grows faster at the same error magnitude. The score is summed across observations and should be compared within the same endpoint population. [Original PHM paper](https://ntrs.nasa.gov/citations/20090029214).

## Outputs and inference

- `artifacts/metrics/<subset>` contains JSONL logs, audit Markdown and JSON, EDA statistics, candidate metrics, controlled comparisons, and endpoint predictions.
- `artifacts/figures/<subset>` contains the EDA and evaluation PNGs.
- `artifacts/models/<subset>/best.joblib` contains the fitted sensor selector, feature settings, imputer, scaler, and estimator. Adjacent metadata records source hashes, exact versions, feature order, and the selected candidate.

Use the reference Python and package versions when loading the artifact. A temporal bundle needs the engine's observed trajectory through the prediction cycle in one input frame. Select the current endpoint from the returned per-cycle predictions. Persisted bundles are local trusted files. A single endpoint row lacks the history required by temporal features.
