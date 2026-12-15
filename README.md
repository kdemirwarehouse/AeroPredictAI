# AeroPredict AI

[![CI](https://github.com/kdemirwarehouse/AeroPredictAI/actions/workflows/ci.yml/badge.svg)](https://github.com/kdemirwarehouse/AeroPredictAI/actions/workflows/ci.yml)

## Key findings

- **FD001 model selection.** GRU leads grouped cross-validation at 17.33 cycles RMSE. On 100 official test endpoints, LSTM, MLP, GRU, and XGBoost span just 14.56–15.58 cycles, giving no clear separation among the four. The frozen CV selection remains GRU. [ADR 008](docs/DECISIONS.md#adr-008--day-2-model-selection), [test ledger](docs/TEST_LEDGER.md#fd001).
- **Uncertainty near failure.** On the recorded FD001 test, the nominal 90% M4 interval covered 92.0% overall. At RUL 0–30, its mean width fell from 47.3 to 17.4 cycles and it covered all 25 engines. Coverage was 75.0% in the 30–80 band. [ADR 011](docs/DECISIONS.md#adr-011--conformal-prediction-intervals), [ADR 016](docs/DECISIONS.md#adr-016--conformal-intervals-v2-narrower-near-failure).
- **Shift and warning fallback.** The GRU incurred a +17.37-cycle RMSE penalty on FD003 training engines. The autoencoder flagged 97.5% of cluster B cutoffs. At a 10-cycle planning time, routing warned engines to a fixed schedule reduced simulated GRU failures from 44 to 0 out of 100. [ADR 012](docs/DECISIONS.md#adr-012--fd001-to-fd003-transfer), [ADR 017](docs/DECISIONS.md#adr-017--anomaly-detection-health-score-and-out-of-distribution-alert), [ADR 020](docs/DECISIONS.md#adr-020--maintenance-decision-simulator).
- **Error and maintenance cost.** At the primary FD001 setting (**L = 10**, failure cost ratio 10), Random Forest (0.005093), GRU (0.005095), and XGBoost (0.005111) show no significant P2 cost difference (all with zero simulated failures; Random Forest − GRU = −0.0000021 [−0.0000402, 0.0000353]), and cost rank correlated 0.571 with overall CV RMSE rank (0.524 with 0–30 RMSE rank). As planning time lengthens, the P2 cost spread across families widens from 0.00118 at L = 5 to 0.00568 at L = 30; XGBoost's leads at L = 5 (0.005078) and L = 30 (0.005651) are observational. [ADR 022](docs/DECISIONS.md#adr-022--cost-based-model-ranking-and-planning-time-sensitivity).
- **SHAP faithfulness and sensor faults.** Replacing the three leading SHAP sensors changed predictions by 16.63 cycles for XGBoost and 17.82 for GRU, versus 7.14 and 8.54 for random replacement. The injected sensor ranked first in 92.6% of GRU zero faults and 95.5% of scale faults. These results cover the tested interventions. [ADR 021](docs/DECISIONS.md#adr-021--shap-explanations-and-their-faithfulness).
- **Decision cards.** GRU and XGBoost emphasize different sensors for the same type of maintenance decision on the same engine (mean Jaccard 0.303). The cards describe the sensor contributions as evidence the model relied on for its RUL estimate. The physical cause of engine failure remains unestablished. [ADR 023](docs/DECISIONS.md#adr-023--explaining-maintenance-decisions).

## Project overview

AeroPredict AI is an aircraft engine prognostics research and education prototype. It uses NASA C-MAPSS sensor histories through the latest observed cycle to estimate remaining useful life (RUL) and study the reliability and simulated maintenance cost of those estimates.

## Dataset

The archive contains FD001–FD004. Day 1 models FD001, a single-regime simulation with high-pressure compressor degradation. It contains 20,631 training rows and 13,096 test rows across 100 engines in each split. Training histories run through failure. Official test histories end at observation cutoffs with gold RUL provided separately. [NASA PCoE dataset repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/), [schema, attribution, and usage terms](docs/DATA_DICTIONARY.md).

## Architecture

```mermaid
flowchart LR
    A[NASA archive] --> B[Verify checksum and parse]
    B --> C[Validate and prepare data]
    C --> E[EDA and audit]
    B --> T[Official training histories]
    T --> S[Seeded engine split]
    S --> F[Fit sensor selection and preprocessing]
    F --> V[Rank candidates on validation endpoints]
    V --> R[Freeze choices and refit]
    T --> R
    B --> N[NASA test histories and terminal labels]
    R --> Q[Score official test endpoints]
    N --> Q
    R --> M[Reloadable model bundle]
    Q --> P[Metrics and figures]
```

The typed Python package shares experiment logic across scripts, notebooks, and tests. See [architecture and evaluation](docs/ARCHITECTURE.md) and [decision records](docs/DECISIONS.md).

## Technology Stack

Python 3.12 is the reference environment. pandas and NumPy handle trajectory alignment and statistics. scikit-learn provides the grouped split, preprocessing, and three regressors. XGBoost supplies the boosted tree baseline. PyYAML holds experiment configuration, joblib serializes the pipeline, and Matplotlib and Jupyter provide reproducible reporting. Ruff and pytest check the code.

## Installation

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c configs/reference-constraints.txt -e '.[dev]'
.\.venv\Scripts\python.exe -m pip check
```

Deep learning models are optional. The base install and CI do not need PyTorch. To add it, install the `dl` extra, and on machines without a GPU prefer the smaller CPU wheel:

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[dev,dl]'
# CPU-only wheel (smaller download), if the default index pulls CUDA builds:
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Diagnostics and explanation modules load PyTorch when needed.

Zero-shot foundation models (ADR 013) need a separate environment so the main venv and CI stay light. Chronos-2, TimesFM 2.5, and Moirai 2.0 are installed there (Python 3.12, CPU wheel, weights from public Hugging Face repositories, no token):

```powershell
python -m venv .venv-fm
.\.venv-fm\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv-fm\Scripts\python.exe -m pip install -e . chronos-forecasting "timesfm[torch]" uni2ts
# uni2ts pins old torch/numpy/pandas/scipy; restore the newer ones afterwards:
.\.venv-fm\Scripts\python.exe -m pip install -U torch --index-url https://download.pytorch.org/whl/cpu
.\.venv-fm\Scripts\python.exe -m pip install -U "numpy>=2" "pandas>=2.2,<3" "scipy>=1.12"
```

`pip check` then reports `uni2ts` and `gluonts` pin violations; Moirai 2.0 ran anyway. The `fm` extra in `pyproject.toml` is informational. `.venv-fm` is git-ignored and all foundation-model imports live under `src/aeropredict/zeroshot/`.

On macOS or Linux use `.venv/bin/python` in place of the Windows interpreter path. The reference constraints record the core Windows/CPython 3.12 environment. Without those constraints, the package resolves versions in the ranges declared by `pyproject.toml`.

## Usage

Using the virtual environment's Python:

```bash
python scripts/download_data.py
python scripts/prepare_data.py --subset FD001
python scripts/train_baseline.py --subset FD001
python scripts/generate_figures.py --subset FD001
python -m jupyterlab
```

The downloader tries NASA-linked URLs and a checksum-matched Zenodo fallback. For a manual download, run `python scripts/download_data.py --archive /path/to/CMAPSSData.zip`. For manually extracted data, place the original `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` in `data/raw/cmapss/`. Repeat with the corresponding filenames for other subsets. The loader reports missing files and validation reports are written under `artifacts/metrics/<subset>/`. Preserve the original archive and source provenance.

`best.joblib` and its metadata are written to `artifacts/models/FD001/`. Use `aeropredict.models.baseline.load_bundle(path)` to reload a trusted local bundle. Pass an engine's observed prefix as a canonical observation DataFrame to `bundle.predict(frame)`. The last returned prediction corresponds to the current cycle if the input is in cycle order.

## Day 1 reproducibility

Seed 42 assigns 80 official training engines to fitting and 20 to validation. Validation uses one seeded internal cutoff per engine. Sensor selection, median imputation, and scaling learn from fitting engines only. Every family is evaluated with snapshot and temporal features and with linear and 125-cycle piecewise training targets. Both evaluation splits use raw RUL. Each family's validation-selected candidate is refitted on all 100 official training engines before opening test data. Compare PHM totals within one split because PHM sums per-engine penalties.

Example notebooks [data understanding](notebooks/01_data_understanding.ipynb), [EDA](notebooks/02_exploratory_data_analysis.ipynb), and [baseline analysis](notebooks/03_baseline_modeling.ipynb) call the package or read its persisted results.

## Baseline Results

On Day 1 all four families selected piecewise supervision. Dummy selected snapshot features and the other families selected temporal features. MAE and RMSE are in cycles. The saved Day 1 bundle is the validation winner.

### Validation · 20 simulated cutoffs

| Model | MAE ↓ | RMSE ↓ | R² ↑ | NASA PHM ↓ |
| --- | ---: | ---: | ---: | ---: |
| Linear Regression | **14.98** | **18.76** | **0.432** | **124.96** |
| XGBoost | 16.99 | 21.38 | 0.262 | 172.26 |
| Dummy | 19.34 | 24.97 | -0.007 | 304.59 |
| Random Forest | 20.26 | 25.86 | -0.080 | 347.84 |

### Official NASA test · 100 endpoints

| Model | MAE ↓ | RMSE ↓ | R² ↑ | NASA PHM ↓ |
| --- | ---: | ---: | ---: | ---: |
| Linear Regression | 15.67 | 19.87 | 0.771 | 716.53 |
| XGBoost | **11.70** | **15.58** | **0.859** | **357.05** |
| Dummy | 35.90 | 43.07 | -0.074 | 33,629.23 |
| Random Forest | 12.86 | 17.34 | 0.826 | 501.54 |

XGBoost had the lowest official test error. That result stays observational because model selection was frozen on validation. [Day 1 findings](docs/PROJECT_STATE.md).

## Day 2: robust evaluation and deep models

**Protocol.** Candidates are scored with 5-fold GroupKFold repeated over 3 seeds on the 100 official FD001 training engines, with five seeded cutoffs per validation engine (true RUL 5-200). Ranking and selection use only cutoffs with true RUL <= 150 (the NASA test maximum is 145). Uncertainty comes from an engine-level 95% bootstrap, and each candidate is compared with the best through a paired difference ([ADR 006](docs/DECISIONS.md)). The deep models (MLP, CNN, LSTM, GRU) read 30-cycle sensor windows with fixed, untuned hyperparameters ([ADR 007](docs/DECISIONS.md)). The selection rule was frozen from CV before the official test was scored ([ADR 008](docs/DECISIONS.md)).

**CV main ranking (top 8 of 16 candidates, 15 folds, RMSE in cycles).**

| # | Candidate | RMSE (mean ± std) | 95% CI | First places | Δ vs best [CI] |
| ---: | --- | ---: | --- | ---: | --- |
| 1 | GRU window | 17.33 ± 1.53 | [16.59, 18.19] | 5 | n/a |
| 2 | LSTM window | 17.92 ± 1.10 | [16.98, 18.97] | 6 | +0.55 [0.00, +1.12] |
| 3 | MLP window | 18.43 ± 1.61 | [17.63, 19.36] | 3 | +1.08 [+0.49, +1.69] |
| 4 | XGBoost temporal piecewise | 19.58 ± 1.72 | [18.40, 20.95] | 1 | +2.26 [+1.27, +3.21] |
| 5 | Random Forest temporal piecewise | 20.50 ± 1.84 | [19.13, 22.03] | 0 | +3.20 [+2.10, +4.29] |
| 6 | XGBoost snapshot piecewise | 21.24 ± 1.89 | [19.68, 23.05] | 0 | +3.95 [+2.56, +5.33] |
| 7 | Random Forest snapshot piecewise | 21.32 ± 1.93 | [19.75, 23.15] | 0 | +4.03 [+2.65, +5.41] |
| 8 | Linear Regression temporal piecewise | 22.34 ± 1.50 | [21.19, 23.62] | 0 | +5.00 [+4.09, +5.95] |

The CNN is 10th (26.10). Mean Kendall tau between fold rankings is 0.873. The full card is `artifacts/metrics/FD001/benchmark_card.md`.

**RUL band findings (CV, RMSE).** For true RUL 0-30 the recurrent models and the MLP are at 5.4-5.5 against 8.3 for XGBoost. For 30-80 they are at 17.2-17.9 against 21.3. In 80-150 the gap is small (GRU 20.1, XGBoost 21.3). **In the short bands the MLP is as good as the LSTM and GRU, so most of the gain comes from feeding the raw sensor window, not from the sequential architecture.** Every model trained on the 125-capped target is biased by about -54 cycles above RUL 150.

**Day 2 official test (100 endpoints, reported run after selection was frozen).** Each family's best CV variant was refit on all 100 training engines. Deep models use the median CV best epoch and three seeds, and the test prediction is the seed mean. PHM is the total penalty over 100 engines. Day 1's table above is unchanged.

| Family | MAE | RMSE | R² | PHM | RMSE 0-30 | RMSE 30-80 | RMSE 80-150 | RMSE over 3 seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **GRU (selected)** | 11.08 | 15.19 | 0.87 | 381.0 | 3.21 | 19.76 | 16.53 | 15.28-15.83 |
| LSTM | 10.98 | 14.56 | 0.88 | 341.8 | 3.33 | 19.01 | 15.79 | 14.80-15.63 |
| MLP | 11.23 | 15.09 | 0.87 | 331.8 | 3.89 | 16.66 | 17.50 | 15.65-15.82 |
| XGBoost | 11.70 | 15.58 | 0.86 | 357.1 | 9.09 | 17.37 | 17.14 | n/a |
| Random Forest | 12.86 | 17.34 | 0.83 | 501.5 | 13.01 | 18.24 | 18.68 | n/a |
| Linear Regression | 15.67 | 19.87 | 0.77 | 716.5 | 18.75 | 20.22 | 20.24 | n/a |
| CNN | 15.50 | 20.40 | 0.76 | 1697.7 | 22.28 | 23.24 | 18.28 | 21.21-22.79 |

The Linear Regression, Random Forest, and XGBoost results match the Day 1 table at its reported precision. LSTM and MLP had lower RMSE than the selected GRU, and LSTM, MLP, and XGBoost had lower PHM scores. The 1.02-cycle RMSE spread among the top four is comparable to the deep models' seed spread. The [test ledger](docs/TEST_LEDGER.md#fd001) records the two invalid scoring attempts and the reported run.

**CV and test agree.** The family ordering is similar (Spearman 0.89 across the seven families), and the CNN is last in both. Test RMSE is about 2–4 cycles lower for six families and 5.70 cycles lower for the CNN. The cause was not investigated; the CV cutoffs cover RUL 5-150 uniformly while the official test has one endpoint per engine over RUL 7-145, so the RUL mix differs. The three leading deep models swap places within 0.6 cycles, so CV picked the right group but not the exact order. For the selected GRU, error is largest in the 30-80 band (19.8), where XGBoost and the MLP are better on the test (17.4 and 16.7), although CV had GRU ahead there. The very short band (0-30) is where the sequence-window models gain most.

Run order: `python scripts/evaluate_cv.py`, `python scripts/select_model.py`, `python scripts/final_evaluation.py` (needs the `dl` extra), then `python scripts/generate_figures.py --stage final`. The selected bundle is `artifacts/models/FD001/day2_selected.pt`, reloadable through `aeropredict.deep.bundle.load_deep_bundle(path).predict(observations)`. The Day 1 bundle is kept. See notebook `04_cv_and_deep_models.ipynb`.

## Prediction intervals

The GRU's point estimate comes with a conformal interval: residuals from the other folds of the same repeat calibrate each fold's engines (cross-conformal), so no calibration engine is the target. The method has changed once. ADR 011 chose a constant-width symmetric interval (M1, about ±29 cycles at 90%); on the official test it covered 91.0% but had a mean width of 47.3 cycles for engines within 30 cycles of failure. ADR 016 (pre-registered) compared an equal-mass Mondrian (M3b) and a normalized score `|error| / (prediction + 10)` (M4, M4a) against M1 in CV and selected **M4**, whose width scales with the predicted RUL: at 90% the interval for engines with RUL below 30 is 17.6 cycles in CV (M1: 47.6) at on-target coverage. On the official test (opened once more, recorded in the [test ledger](docs/TEST_LEDGER.md)), 90% intervals covered 92.0% of the 100 endpoints (80% intervals: 84.0%) with mean widths of 53.9 and 43.1 cycles and 17.4 cycles below RUL 30, where all 25 engines were covered. The trade-off is wider intervals for long-lived engines (72.9 cycles at RUL 80–150 on the test and 73.5 versus 60.7 cycles in CV) and the 30-80 band stays under-covered (75% at the 90% level, 20 engines). Intervals are calibrated for true RUL up to 150. Use `load_deep_bundle(path).predict_interval(observations, level)` (add `method="m1_symmetric"` for the old interval); figures come from `python scripts/generate_figures.py --stage conformal`. Details are in the [decision record](docs/DECISIONS.md).

## Transfer to FD003

Models trained on FD001 (one fault type) were scored on the FD003 training engines (two fault modes) at the same cutoffs as an in-domain cross-validation, with sensor selection and scaling kept from FD001 (ADR 012). The FD003 official test was not used. At true RUL up to 150, in-domain fold-mean RMSE ranged from 17.84 to 18.91 cycles. Under transfer it reached 26.40 (XGBoost), 35.24 (GRU), 36.43 (LSTM), and 95.55 (MLP). The pooled penalties were +7.68, +17.37, +17.96, and +77.67 cycles, respectively, with all 95% intervals above zero. Models predict failure too late near the end of life (GRU bias +33 cycles at RUL 0-30). The loss sits in one group of 43 longer-lived engines found by unsupervised clustering (the other 57 transfer without loss); the clusters are exploratory and not fault types. FD001-calibrated nominal 90% M1 intervals covered 69.2% of the GRU's transfer predictions. See [decision record](docs/DECISIONS.md) and `python scripts/evaluate_transfer.py`.

## Zero-shot foundation models

Chronos-2, TimesFM 2.5, and Moirai 2.0 small forecast without training, but they output a future series, not RUL. So a linear health index (HI, 1 early in life and 0 near failure, fitted on the fitting engines of each fold) is forecast 200 cycles ahead and RUL is the first step at which the median forecast reaches a threshold (the median HI at the last cycle of the fitting engines). Nothing is fine-tuned and the official test was not used (ADR 013, fixed before any code). With the full CV protocol, RMSE at true RUL up to 150 is 75.97 for a straight-line extrapolation of the HI (`zs_hi_linear`), 97.54 for Chronos-2 with covariates, 104.25 for Chronos-2, 116.44 for Moirai 2.0, and 120.03 for TimesFM 2.5, against 17.33 for the GRU: **the foundation models do not beat the straight line, and none comes close to the trained models**. The cause is mostly the pre-registered HI and threshold: a median threshold is reached before failure by only 50% of engines, and even the engine's own true future HI gives RMSE 93.4. The forecasts are nearly flat, so they predict failure far too late, and the approximate 80% quantile bands cover 5 to 8% of true RUL. Model cards do not mention C-MAPSS, but they do not list every training series. Run a model with `.\.venv-fm\Scripts\python.exe scripts/evaluate_cv.py --models zs_chronos2_uni` (`zs_hi_linear` runs in the main venv); figure: `generate_figures.py --stage zeroshot` in `.venv-fm`. Details are in the [decision record](docs/DECISIONS.md).

Zero-shot v2 moved the threshold to the 90th percentile of the fitting engines' end-of-life HI. This lowered the oracle RMSE from 93.4 to 42.7 cycles, while the straight line (71.19 RMSE) still led every foundation model. [ADR 014](docs/DECISIONS.md#adr-014--zero-shot-v2-pre-registered-threshold-change).

## Operating conditions (FD002 and FD004)

FD002 and FD004 mix six flight conditions. [ADR 015](docs/DECISIONS.md) adds a per-fold normalization: KMeans (k = 6) on the three setting columns, then each sensor is z-scored within its own condition, all fitted on the fitting engines only (`--operating-conditions normalized`; the default `raw` leaves FD001 and FD003 unchanged). The clusters match the six documented conditions exactly. On the training engines (official tests unopened, main RMSE at true RUL ≤ 150, 15 folds), normalization lowers the error in all ten paired comparisons, for example XGBoost temporal piecewise 22.15 to 20.49 (FD002) and 22.86 to 21.06 (FD004), MLP 25.85 to 21.04 and 26.20 to 20.16. A normalized GRU gets 19.72 and 19.84. Even normalized, the subsets are 0.8 to 2.6 cycles harder than FD001. Simulated data, one seed per fold, no tuning.

## Anomaly detection

[ADR 017](docs/DECISIONS.md) (pre-registered) adds an Isolation Forest (on 30-cycle window summaries) and an MLP autoencoder (on the flattened window, reconstruction error as score) for two separate uses. **Health score:** fitted on cycles 1 to 30 of the fitting engines only, converted to a 0-to-1 percentile, alarm at the 99th percentile of healthy scores. On the 100 FD001 validation engines the Isolation Forest correlates with the true RUL at Spearman -0.70 (autoencoder -0.50), alarms every engine a median of 48 cycles before failure (autoencoder 23), and has no false alarm at RUL above 125 at the cutoffs (autoencoder 1.2%). **Out-of-distribution (OOD) warning:** fitted on all FD001 windows, it fires on 0.2% (IF) and 1.4% (AE) of FD001 validation cutoffs, 0.6% and 2.6% on FD003 cluster A, 26.2% and 97.5% on FD003 cluster B, and 100.0% and 99.9% on raw FD002. On FD003, GRU error at the unwarned points drops from RMSE 35.3 to 24.9 (IF, 13.2% of points withheld) or 17.5 (AE, 41.2% withheld). Coverage of the nominal 90% M4 interval increases from 74.3% to 84.3% and 91.5%, respectively. Warned points have biases of +65.6 and +31.8 cycles. The warning is concurrent with the error, not an advance notice, it rests on one source-target pair, and no official test was opened. Run `python scripts/evaluate_anomaly.py` (about 3 minutes; the autoencoder needs the `dl` extra, without torch only the Isolation Forest runs) and `python scripts/generate_figures.py --stage anomaly`.

## Sensor fault robustness

[ADR 018](docs/DECISIONS.md) (pre-registered) injects five faults into the raw input window at evaluation time only (freeze, zero, 3σ noise, slow drift of 0.05σ per cycle, and a 5% scale error), active for the last 15 of the 30 window cycles, one of the 15 GRU sensors at a time and three pairs of the most important ones (sensors 14, 11, 4 by the GRU's permutation importance), and measures the repeat-0 fold models of the GRU and XGBoost (reproduced exactly with the Day 2 settings, nothing retrained on faulty data), the M4 90% interval, the ADR 017 detectors, and three rule-based sensor checks. On 400 cutoffs the GRU is hurt badly by zero (RMSE +43.5 on average over sensors, bias +36.8 cycles, late) and scale faults (+37.9) and little by freeze (+0.6), drift (+0.9), and noise (+3.6); XGBoost is hardly affected by any (at most +2.8). Under a zero fault the GRU's nominal 90% interval covers 40.8% (90.8% on clean inputs). The autoencoder warns on every zero and scale fault. The combined detector warning rates are 0.6% for single-sensor freeze and 0.7% for drift. The rule checks catch 93.4% of freezes, every zero and scale fault, 98.5% of noise faults, and 7.3% of drifts. By the registered definition (late by 10 cycles or more and warned in under 50% of cases) there is **no silent dangerous fault**; this is conditional on fault sizes that make the harmful faults obvious. LSTM and MLP were skipped (60-minute budget), and no official test was opened. Run `python scripts/evaluate_sensor_faults.py --stage importance`, then `--stage faults --models xgboost gru`, then `python scripts/generate_figures.py --subset FD001 --stage faults` (needs the `dl` extra; the first stage reproduces the fold models and took 88 minutes).

## Engine-specific labels

[ADR 019](docs/DECISIONS.md) (pre-registered) asks whether setting each training engine's RUL cap at its own degradation onset (found with the ADR 017 Isolation Forest, using only the fold's fitting engines) beats the fixed 125-cycle cap. In practice 98.3% of the caps fall on the lower clip of 80 (the sustained alarm comes a median of 41 cycles before failure), so the test is close to "cap 80 against cap 125". It does not help: XGBoost temporal 19.67 to 30.00, MLP 18.49 to 30.29, and GRU 17.41 to 30.24 RMSE (true RUL up to 150, worse in all 15 folds). Only the 30–80 band improves (6 to 8 cycles); 80–150 is about 20 cycles worse, and the GRU's M4 intervals become about 1.7 times wider. Run `python scripts/evaluate_cv.py --subset FD001 --models gru --label-cap onset` (also `xgboost`, `mlp`), then `python scripts/evaluate_onset.py --subset FD001 --stage report` and `python scripts/generate_figures.py --subset FD001 --stage onset`. The default `--label-cap fixed` is the unchanged pipeline, the official test was not opened, and the GRU selection stands.

## Maintenance decisions

[ADR 020](docs/DECISIONS.md) (pre-registered) turns the RUL estimates into maintenance decisions and compares policies by cost per cycle instead of RMSE. Every engine is simulated cycle by cycle: a policy sees only the past, a maintenance needs 10 cycles of planning, planned maintenance costs 1 and a failure costs 10 (2 to 50 as sensitivity). On the 100 FD001 validation engines a threshold on the GRU or XGBoost estimate costs 0.0051 per cycle against 0.0049 for an oracle that knows the failure cycle, 0.0087 for a fixed schedule, and 0.0485 for running to failure. The M4 lower bound is a monotonic transformation of the point estimate, so it gives a similar cost without using width as a separate signal. With FD001 thresholds applied to FD003, the GRU point policy had 44 failures and cost 0.0205 per cycle. The warning fallback had zero GRU failures and cost 0.0062. XGBoost went from 45 failures to one. `python scripts/evaluate_maintenance.py --stage predictions`, then `--stage simulate`, then `python scripts/generate_figures.py --stage maintenance`. Simulated data, a stylised cost model, no official test opened.

[ADR 022](docs/DECISIONS.md#adr-022--cost-based-model-ranking-and-planning-time-sensitivity) compares the FD001 model families by simulated maintenance cost at planning times of 5, 10, 20, and 30 cycles. It reuses the ADR 020 cycle table and estimates missing families on the original validation folds. Run `python scripts/evaluate_cost_ranking.py` and `python scripts/generate_figures.py --subset FD001 --stage cost_ranking`. The local `cost_ranking.{csv,json,md}` reports compare cost with the historical CV error and include paired engine-level intervals against the GRU.

At L = 10 and failure cost ratio 10, Random Forest, GRU, and XGBoost had similar costs; their paired intervals did not establish a lower-cost replacement for the Day 2 GRU. At L = 5 and ratio 10, XGBoost led P2 and the GRU ranked fifth. Cost rankings also changed at L = 20 and 30. PatchTST was skipped when its first fold exceeded the registered time window. See ADR 022 for results and limits.

## Explainability

[ADR 021](docs/DECISIONS.md#adr-021--shap-explanations-and-their-faithfulness) explains saved FD001 XGBoost and GRU fold predictions with SHAP. Near failure, sensor 4 leads for XGBoost and sensor 11 for the GRU. Replacing the highest-attributed sensors with fitting averages changes predictions more than random replacement for both models. The study also examines the saved GRU under FD003 distribution shift and single-sensor faults.

```bash
python -m pip install -e '.[xai,dl]'
python scripts/evaluate_shap.py
python scripts/generate_figures.py --subset FD001 --stage shap
```

The evaluation reads training histories and trusted saved checkpoints. It writes a local summary, CSVs and reusable raw attribution arrays under `artifacts/metrics/`. The figure command uses those tables without SHAP.

[ADR 023](docs/DECISIONS.md#adr-023--explaining-maintenance-decisions) explains the simulator's maintenance decisions with [versioned JSON](src/aeropredict/explain/schema.json) and deterministic English and Turkish cards. Each record includes the RUL estimate, threshold, M4 interval, signed sensor contributions, recent trends, warnings, rule checks, and evidence sources. FD001 has 100 decisions for each of GRU and XGBoost. FD003 has 47 GRU warning fallbacks. The FD003 XGBoost checkpoint was unavailable.

```bash
python scripts/explain_decisions.py
python scripts/generate_figures.py --subset FD001 --stage decision_explanations
```

The first command uses the existing ADR 018 model checkpoints, ADR 020 cycle and outcome tables, and matching ADR 021 attributions. It writes one `decision_explanations.jsonl` per subset, `decision_explanations_summary.{json,md}` under `artifacts/metrics/FD001/`, and bilingual Markdown cards under `artifacts/reports/decision_cards/`. The figure stage plots the representative decision, sensor-replacement comparison, and agreement between models. The evaluation uses training histories and saved models.

## Experiment tracking

[ADR 024](docs/DECISIONS.md#adr-024--mlflow-tracking-and-historical-backfill) adds local-only MLflow experiment tracking backed by `mlflow.db` (SQLite) and `mlruns/` at the repository root (both git-ignored; no remote server or credentials). The base install and CI run without `mlflow`; all `mlflow` imports stay inside `src/aeropredict/tracking/`.

```bash
python -m pip install -e ".[dev,mlops]"
python scripts/backfill_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

`scripts/backfill_mlflow.py` idempotently imports saved ADR 006–023 JSON/CSV summaries without rerunning experiments or opening official test sets and verifies zero numeric difference against every source file. For new runs, pass `--mlflow` (off by default) to `scripts/evaluate_cv.py`, `scripts/evaluate_conformal.py`, or `scripts/evaluate_cost_ranking.py`.

## Visualizations

![Validation and official test RMSE for the four baselines](artifacts/figures/FD001/model_comparison.png)

[Sensor degradation trajectories across three FD001 engines](artifacts/figures/FD001/sensor_trajectories.png). The reporting command produces 13 figures in `artifacts/figures/FD001/`, including sensor distributions, RUL correlation, residuals, actual versus predicted RUL, grouped feature importance, and signed per-engine errors.

## Project Structure

| Path | Contents |
| --- | --- |
| `configs/` | Data acquisition, training protocol, and reference constraints |
| `src/aeropredict/` | Ingestion, validation, features, regressors, metrics, and diagnostics |
| `scripts/` | Download, prepare, train, and generate figures |
| `notebooks/` | Data understanding, EDA, benchmark, and reliability walkthroughs |
| `tests/` | Data, causal history, grouped splitting, scoring, and serialization checks |
| `data/`, `artifacts/` | Local source data, derived tables, models, and reports. Two figures are checked in as previews |
| `docs/`, `AGENTS.md` | Architecture, technical decisions, benchmark state, and handoff |

## Roadmap

Days 1–5 cover benchmarking, transfer, reliability, and maintenance decisions. Day 6 covers experiment tracking, tuning, and model registration before the streaming and reporting prototype. [Roadmap](docs/ROADMAP.md).

## Testing

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python -m nbconvert --to notebook --execute --output-dir=artifacts/notebooks notebooks/05_reliability_and_decisions.ipynb
```

Run the [Day 5 notebook](notebooks/05_reliability_and_decisions.ipynb) locally to view existing result tables. It skips sections with missing inputs. CI runs Ruff and pytest. See the [handoff](docs/AGENT_HANDOFF.md#day-6-starting-point) for artifact locations and Windows verification commands.

## Limitations

FD001 has one simulated operating regime and one failure mode. The Day 1 split used 20 validation engines, while later grouped CV reuses engines across repeats. Validation cutoffs and official test endpoints have different RUL distributions. The 125-cycle cap is an experimental assumption. The results characterize a research and education prototype. Operational deployment in aviation would require real-world data, external validation, safety review, and certification.

## References

- [NASA Prognostics Center of Excellence dataset repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).
- [Saxena et al., Damage Propagation Modeling for Aircraft Engine Prognostics](https://ntrs.nasa.gov/citations/20090029214).
- [C-MAPSS sensor descriptions](https://pmc.ncbi.nlm.nih.gov/articles/PMC7038523/).
- [Example of a 125-cycle piecewise training label](https://www.mdpi.com/2226-4310/11/10/809).
