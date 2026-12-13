# Agent handoff

## Last completed task

Day 1 built and published a local FD001 benchmark. NASA Open Data supplied the verified inner archive on 2026-12-10. The NASA PCoE S3 address returned 403 and the direct catalog curl request also returned 403 in an earlier attempt. The Python downloader succeeded with the catalog URL. The independently downloaded Zenodo ZIP has the same digest.

## Where to start

- Read [AGENTS.md](../AGENTS.md), [project state](PROJECT_STATE.md), and [decision records](DECISIONS.md) before changing the benchmark.
- `src/aeropredict/data/` handles input, labels, validation, and group splits. `src/aeropredict/features/engineering.py` owns causal windows and fitted sensor filtering.
- `src/aeropredict/models/experiment.py` owns candidates, selection, official scoring, and saved metadata. `src/aeropredict/evaluation/` owns metrics and plots.
- `configs/data.yaml` and `configs/training.yaml` define the reference protocol. The reference environment is CPython 3.12.10, pip 25.0.1, and the core pins in [reference constraints](../configs/reference-constraints.txt).

## Commands and verification

- Installed using `python -m pip install -e '.[dev]'`. `python -m pip check` reported no broken requirements.
- Ran `python scripts/download_data.py`, then `python scripts/prepare_data.py --subset FD00x` for each subset. Every validation report passed.
- Ran `python scripts/train_baseline.py --subset FD001`. The winning bundle reloaded with identical prediction values on the 100 official test endpoints.
- Ran `python scripts/generate_figures.py --subset FD001` for each stage and `python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=180 --output-dir=artifacts/notebooks "notebooks/*.ipynb"`. All notebooks executed.
- Ran Ruff lint and format checks and seven pytest tests. In the Windows managed shell, pytest's default temporary directory could not be traversed. Use `python -m pytest -q --basetemp (Join-Path artifacts ([guid]::NewGuid().ToString())) -p no:cacheprovider` from PowerShell if needed. The initial test attempt also overlapped editable installation and had to be rerun after pip finished.
- scikit-learn 1.10 requires estimator tags for `check_is_fitted`. `EngineFeatures` inherits `BaseEstimator` and the final compatibility test passed. The local notebook kernel used a selector-thread fallback under Windows and completed execution.

## Day 2 addendum

`src/aeropredict/data/splitting.py` has `repeated_group_folds` and `multi_cutoff_endpoints`. `src/aeropredict/evaluation/cross_validation.py` owns fold scoring and outputs. Run `python scripts/evaluate_cv.py --subset FD001` (about 25 minutes) or add `--protocol day1_holdout` for the Day 1 split. Outputs go to `artifacts/metrics/FD001/cv_*`. Predictions are Parquet when pyarrow is installed, otherwise CSV (the project venv uses CSV). Under Windows run pytest with `--basetemp artifacts/<new dir>` to avoid the temp directory permission error. Do not open the official test for protocol choices.

## Benchmark card

`src/aeropredict/evaluation/benchmark.py` builds the card from `cv_predictions`; `benchmark_figures.py` draws the two figures (`generate_figures.py --stage benchmark`). Run `python scripts/evaluate_cv.py --subset FD001 --card-only` to regenerate it in seconds. Ranking and selection use only true RUL ≤ `protocol.selection_max_rul` (150); never select on the 150+ band. Bootstrap resamples whole engines (`protocol.bootstrap_resamples`), and the paired interval against the best candidate decides "indistinguishable". Results are in [project state](PROJECT_STATE.md). PHM in the card is a mean per cutoff, not the fold sum. The official test remains unopened for Day 2 choices.

## Deep pipeline

Install with `python -m pip install -e '.[dev,dl]'` (CPU wheel: `--index-url https://download.pytorch.org/whl/cpu`). `src/aeropredict/deep/windows.py` (NumPy only) builds causal windows and the early-stopping engine split; `training.py` has `seed_everything` and `DeepRegressor` (`fit(fitting_frame)`, `predict(validation_frame, rows)`); `models.py` registers architectures (only `mlp` so far; add LSTM/GRU/CNN there and to `DEEP_MODELS` in `cross_validation.py`). Run `python scripts/evaluate_cv.py --subset FD001 --models mlp --quick` (one repeat, about 75 s on CPU) or drop `--quick` for 3 repeats. New model rows are merged into `cv_predictions`; other models' rows stay. Tests that need torch skip without it. See ADR 007.

## Sequence models

`mlp`, `lstm`, `gru`, and `cnn` all have full 15-fold runs in `cv_predictions` with the speed-only settings in `deep` (`train_window_stride` 2, `num_threads` 10, batch 256; ADR 007 addenda), and the card shows 15 common folds. Hyperparameters in `deep.models` are fixed and must not be tuned on CV (Day 6 Optuna task). Rerun one model with `python scripts/evaluate_cv.py --subset FD001 --models gru` (other models' rows stay). Full-run time on the reference CPU: MLP 0.5 min, CNN 2 min, LSTM 15 min, GRU 48 min under load (about 25 when idle); per-fold fit time, epochs, best epoch, and parameters are in `cv_metrics.csv`. Next: run the official test once for the frozen candidates, as a separate task.

## Day 2 closing and Day 3 starting point

Day 2 is complete (see [project state](PROJECT_STATE.md), ADR 006-008). `python scripts/select_model.py` freezes the selection from the benchmark card; `python scripts/final_evaluation.py --subset FD001` refits each family's best variant on all training engines and scores the official test, and refuses to rerun without `--force`. The Day 2 test outputs are `day2_*` files in `artifacts/metrics/FD001/`; the Day 1 test table is unchanged. The selected GRU bundle is `artifacts/models/FD001/day2_selected.pt`, loaded with `aeropredict.deep.bundle.load_deep_bundle`. Do not use the official test for further model choices.

Day 3 scope: PatchTST/Transformer on the same windows and protocol, conformal prediction intervals, a model trained on FD001 and tested on FD003, a zero-shot Chronos-2, TimesFM, and Moirai trial on a health index, and an investigation of why the CNN trails. Reuse `evaluate_cv.py --models` for new deep models (register them in `deep/models.py` and `DEEP_MODELS`), score them with the same card, and keep hyperparameter tuning (Optuna) as its own task. Caveat: the three deep models at the top are within one CV and one test cycle of each other.

## Branch and PR workflow

`main` is ruleset-protected: work happens on `feat/`, `fix/`, `docs/`, or `chore/` branches and enters through pull requests that only the repository owner merges. `.claude/settings.json` denies merge commands and pushes to `main`. See [AGENTS.md](../AGENTS.md).

## Continuity

The raw archive documentation reverses FD004 engine counts and misnumbers the last sensor. Actual files have 249 training engines, 248 test engines, and 21 sensor channels in 26 total fields. Keep source bytes, terminal label ordering, and training/test ID namespaces intact. When loading the temporal bundle, supply the observed prefix rather than the endpoint alone. Variance filtering was fitted on the 80 fitting engines for selection and refitted on the full official training set when producing the final bundle.

Start Day 2 with repeated GroupShuffleSplit or GroupKFold and seeded cutoff sensitivity. Report uncertainty on group-level metrics, rank stability, and error by RUL band. Treat the Day 1 official test results as historical evidence and document new choices before future scoring.

## Day 3 · CNN diagnosis

ADR 009 records the diagnosis. `python scripts/diagnose_cnn.py --subset FD001 [--models cnn mlp lstm]` reruns the single-fold checks (about 2 min with all three; writes `cnn_diagnosis.json`, local). The one real defect was BatchNorm counting padded steps; `cnn_v2` (`MaskedCNNv2`, `MaskedBatchNorm1d` in `deep/models.py`) fixes it with identical hyperparameters, and `evaluate_cv.py --models cnn_v2` (about 3 min) merges its rows next to `cnn`. It scores 25.96 against 26.10 for `cnn`, so the CNN's weakness is not this bug (overfitting: training RMSE 6.0 against 21.4 on held-out engines). Do not tune the CNN outside the Day 6 Optuna task. `cnn_v2` is not in `COMPLEXITY_ORDER` in `evaluation/selection.py` and `final.py`'s `DEEP` tuple, so extend those before rerunning `select_model.py` or `final_evaluation.py` on the new card. The official test was not opened and the GRU selection stands. Untested ideas: temporal-position-aware pooling or a last-step readout, depth and kernel, stronger regularisation.

## Day 3 · Transformer baselines

`transformer` and `patchtst` live in `deep/models.py` (ADR 010) and are in `DEEP_MODELS`; settings are in `deep.models`. `python scripts/evaluate_cv.py --subset FD001 --models transformer` takes about 15 min and its rows are in `cv_predictions` (main RMSE 20.49, 5th). `patchtst` now has full CV rows (4th, main RMSE 18.85; ADR 010 addendum): about 500 s per fold and 2 hours for 15 folds. To rerun it use `--models patchtst`, then `--card-only`. Neither model is in `COMPLEXITY_ORDER` (`selection.py`) or `DEEP` (`final.py`); extend them before rerunning selection or the final evaluation. The selection stays GRU and the official test is unopened. `scripts/diagnose_cnn.py --models transformer mlp gru` gives train versus early-stopping error for any deep model.

## Day 3 · Conformal intervals

ADR 011. `python scripts/evaluate_conformal.py --subset FD001` (seconds; reads `cv_predictions`) rebuilds the CV tables, applies the selection rule, and writes `day2_selected_conformal.json` next to the bundle. `python scripts/evaluate_conformal_test.py --subset FD001` scores the official test once and refuses a rerun without `--force`; it already ran, so do not rerun it to tune anything. `DeepBundle.predict_interval(observations, level)` (levels are free: the stored calibration residuals are re-quantiled) is what the Day 7 API and the Day 8 dashboard should call; it needs the calibration JSON beside the `.pt` file. Calibration uses cutoffs with true RUL ≤ 150, so intervals say nothing about RUL above 150. If a better model replaces the GRU, rerun `evaluate_conformal.py` for it; the selected method may change. Selected: M1 symmetric (about ±29 cycles at 90%). Known weakness: the 30–80 band is under-covered on the test.

## Day 3 · FD001 to FD003 transfer

ADR 012. Order: `python scripts/evaluate_cv.py --subset FD003 --models xgboost mlp lstm gru` (about 45 min, in-domain reference, run first), then `python scripts/evaluate_transfer.py --source FD001 --target FD003` (about 5 min; `--card-only` rebuilds the card from the saved predictions), then `python scripts/generate_figures.py --subset FD003 --stage transfer`. Transfer uses `day2_selected.pt` for the GRU and refits XGBoost, MLP, and LSTM on all FD001 engines with Day 2 epochs. Only training files are read: the FD003 test and label files must stay closed (a test guards this) so the later official FD003 evaluation is clean. Findings: large transfer penalties (XGBoost +7.7, GRU +17.4, LSTM +18.0, MLP +77.7 RMSE), concentrated in one inferred cluster of longer-lived engines, late predictions near end of life, and FD001 conformal intervals covering only 61%/69% instead of 80%/90%. Do not use FD001-fitted scaling on other subsets without a shift check. Untested ideas: refitting scaling on the target, robust scaling, training on FD001+FD003, and why trees degrade least.

## Day 3 · Zero-shot foundation models

ADR 013. Code is in `src/aeropredict/zeroshot/`; foundation-model imports exist only in `forecasters.py` (lazy, inside each class), so the main venv and CI run without them (a test blocks the packages and imports everything). Foundation models run in the separate, git-ignored `.venv-fm` (README has the install steps; `uni2ts` pins old torch/numpy/pandas/scipy, so those were reinstalled newer afterwards and Moirai runs outside its declared versions). Run `zs_hi_linear` in the main venv and the other four in `.venv-fm`, one at a time: `.\.venv-fm\Scripts\python.exe scripts/evaluate_cv.py --subset FD001 --models zs_chronos2_uni` (47 s; `zs_timesfm25` 2 min, `zs_moirai2` 3.5 min, `zs_chronos2_cov` 9 min; weights are cached in the Hugging Face cache). Rows merge into `cv_predictions.csv` with the extra columns `rul_lo`, `rul_hi`, `context_length`, `threshold` (NaN for other models); `save_table` keeps CSV when a CSV exists, so the pyarrow in `.venv-fm` does not fork the file. Then `python scripts/evaluate_cv.py --subset FD001 --card-only`, `python scripts/evaluate_zeroshot_report.py` (error by band, interval coverage, HI quality, and an oracle ceiling), and `generate_figures.py --stage zeroshot` in `.venv-fm`. Result: no foundation model beats the straight-line HI extrapolation (RMSE 75.97 against 97.5 to 120.0; GRU 17.33). The binding limit is the pre-registered median threshold: only 50% of engines cross it before failure and a perfect HI forecast gives RMSE 93.4. The settings are frozen in the ADR; a better threshold (for example the 90th percentile of the end-of-life HI) or a nonlinear HI is a new experiment with its own ADR, not an edit of this one. The official test is unopened and the GRU selection stands.

## Day 3 · Zero-shot v2

ADR 014 (separate from ADR 013, which stays as written). `HealthIndex(threshold_quantile)` defaults to 0.5 (v1); `zs2_*` models use 0.9 and write `feature_mode` `health_index_v2`. Run `zs2_hi_linear` in the main venv and the others in `.venv-fm` one at a time (about 50 min in total on the reference CPU, `zs2_chronos2_cov` about 10 to 35 min depending on load), then `python scripts/evaluate_cv.py --subset FD001 --card-only` and `python scripts/evaluate_zeroshot_report.py --version 2` (writes `zeroshot_report_v2.json`, including the ceiling test). The v1 report and figure stage still read only `zs_` rows. Result: oracle ceiling 93.4 to 42.7 but no foundation model beats the straight line (71.19). Do not tune the percentile; any further change (nonlinear HI, other rule) needs a new ADR. The official test is unopened.

## Day 3 · Operating-condition normalization

ADR 015. `python scripts/evaluate_cv.py --subset FD002 --models xgboost` (raw, about 4 min), the same with `--operating-conditions normalized`, then `--models mlp` (about 1 min each) and `--models gru --operating-conditions normalized` (about 20 min FD002, 55 min FD004 under load); `--card-only` rebuilds the card and `python scripts/evaluate_opnorm_report.py --subset FD002` writes `opnorm_report.json` (paired intervals, bands, FD001 reference; it reads `artifacts/metrics/FD001/cv_predictions` if present). Raw and normalized rows live in one `cv_predictions` (feature mode suffix `+opnorm`); `merge_results` replaces by (model, feature mode). The normalizer is fitted per fold inside `run_cv` through `normalize_fold`; a new variant must do the same, never fit on validation or test engines. Constant-within-condition sensors have float-noise spread, so the zero-spread rule uses a relative tolerance (bug fixed, see ADR 015). Results: normalization helps in all ten paired comparisons; normalized GRU leads on both subsets. Official tests of FD002 and FD004 are unopened. Untested: Random Forest, LSTM, CNN on these subsets, condition as a model input, and an FD002/FD004 official evaluation.

## Day 4 · Conformal intervals v2

ADR 016 and [docs/TEST_LEDGER.md](TEST_LEDGER.md). `python scripts/evaluate_conformal.py --subset FD001` (seconds) rebuilds the ADR 011 and ADR 016 CV tables from `cv_predictions`, applies the v2 rule (`conformal_v2_selection.json`; M4 normalized selected) and writes `day2_selected_conformal.json` (method name inside) plus `day2_selected_conformal_m1.json` beside the bundle. `evaluate_conformal_test.py --method m4_normalized` already ran once (`day4_conformal_test.json`) and refuses a rerun without `--force`; do not rerun it to tune anything. `c = 10` and four buckets are fixed by the ADR. `DeepBundle.predict_interval(observations, level, method=None)` is what the Day 7 API should call; pass `method="m1_symmetric"` for the old constant-width interval. Known weaknesses: the 30–80 band is under-covered on the test (75% at the 90% level) and long-lived engines (RUL 80–150) get wider intervals than with M1. **Every future official-test opening must add a row to the ledger** (rule in AGENTS.md).

## Day 4 · Anomaly detection

ADR 017. Code: `src/aeropredict/anomaly/` (`features.py`, `detectors.py`, `health.py`; torch is imported only inside `AutoencoderDetector`, and `available_detectors()` drops it without torch), experiments in `evaluation/anomaly.py`, Markdown in `evaluation/anomaly_report.py`, figures in `evaluation/anomaly_figures.py`. Run `python scripts/evaluate_anomaly.py` (about 3 minutes; needs `artifacts/metrics/FD003/transfer_predictions.csv` and `transfer_clusters.csv` from ADR 012 and `artifacts/models/FD001/day2_selected_conformal.json` from ADR 016; `--detectors isolation_forest` runs without torch), then `python scripts/generate_figures.py --subset FD001 --stage anomaly`. Outputs go to `artifacts/metrics/FD001/anomaly_*` (JSON, Markdown, and per-point CSVs, all local). The detector settings, the 99th percentile, W = 30, and the seeds are fixed by the ADR; changing them is a new ADR. Only training files are read: the FD003 and FD002 test and label files stay closed and the test ledger has no ADR 017 row. Open ideas: warning lead time on FD003 trajectories (all cycles, not cutoffs), the Day 7 API exposing health score and warning next to the interval, a detector on operating-condition-normalized FD002 and FD004, widening or recalibrating the conformal interval when the warning fires, and a combined IF plus autoencoder rule.

