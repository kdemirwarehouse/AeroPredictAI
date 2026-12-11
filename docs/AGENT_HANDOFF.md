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

`lstm`, `gru`, and `cnn` are registered in `deep/models.py` and `DEEP_MODELS`; hyperparameters are fixed in `deep.models` of `configs/training.yaml` and must not be tuned on CV (Day 6 Optuna task). On the reference CPU a fold takes about 15 s (MLP), 140 s (CNN), 465 s (LSTM), and about 570 s (GRU), so full 15-fold runs project to about 4, 35, 116, and 143 minutes. Only the MLP has a full run; LSTM and CNN have `--quick` rows (repeat 0) and GRU has none. The benchmark card therefore compares on the 5 common folds until the others run fully (for example `python scripts/evaluate_cv.py --subset FD001 --models gru`). Per-fold time, epochs, best epoch, and parameters are in `cv_metrics.csv`.

## Paused: speed-up of the sequence models (2026-12-11)

Work stopped by the user before any speed-up was applied; no code or config changed after PR #4 (open, not merged). Measured so far: batch size 256, 14,144 training windows and 56 steps per epoch on fold 0, 15 retained sensors, `torch.get_num_threads()` = 10 (10 physical cores, 16 logical), typically 12–32 epochs. Planned, not done: apply the same speed-only settings to all four deep models and write them to `deep` in `configs/training.yaml` (`batch_size` 256, `train_window_stride` 2 for training windows only, `num_threads` 10, pre-built tensors with no DataLoader workers) without looking at scores, note this in ADR 007, rerun `--quick` for the four models, and run a model fully only if its projection is under 45 minutes. The per-epoch timing script was not run (a scratch script named `profile.py` shadowed the standard library and failed). No training process is running. LSTM, GRU, and CNN still have no full runs, so the card compares on 5 folds.

## Branch and PR workflow

`main` is ruleset-protected: work happens on `feat/`, `fix/`, `docs/`, or `chore/` branches and enters through pull requests that only the repository owner merges. `.claude/settings.json` denies merge commands and pushes to `main`. See [AGENTS.md](../AGENTS.md).

## Continuity

The raw archive documentation reverses FD004 engine counts and misnumbers the last sensor. Actual files have 249 training engines, 248 test engines, and 21 sensor channels in 26 total fields. Keep source bytes, terminal label ordering, and training/test ID namespaces intact. When loading the temporal bundle, supply the observed prefix rather than the endpoint alone. Variance filtering was fitted on the 80 fitting engines for selection and refitted on the full official training set when producing the final bundle.

Start Day 2 with repeated GroupShuffleSplit or GroupKFold and seeded cutoff sensitivity. Report uncertainty on group-level metrics, rank stability, and error by RUL band. Treat the Day 1 official test results as historical evidence and document new choices before future scoring.
