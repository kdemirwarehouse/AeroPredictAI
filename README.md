# AeroPredict AI

[![CI](https://github.com/kdemirwarehouse/AeroPredictAI/actions/workflows/ci.yml/badge.svg)](https://github.com/kdemirwarehouse/AeroPredictAI/actions/workflows/ci.yml)

## Project Overview

AeroPredict AI is an aircraft engine prognostics research and education prototype. Day 1 delivers a reproducible remaining useful life (RUL) benchmark for simulated turbofan engines using NASA C-MAPSS.

## Problem Statement

An engine's degradation history is noisy and multivariate. Given the sensor history through the latest observed cycle, estimate how many operational cycles remain before simulated failure.

## Project Objectives

- Verify source data and document sensor semantics.
- Compare linear and piecewise RUL training labels, with and without causal time-series features.
- Benchmark reproducible regressors on held-out engines and NASA's official test endpoints.
- Persist a reloadable model with preprocessing and input metadata.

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

All `torch` imports live under `src/aeropredict/deep/`.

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

## Reproducibility

Seed 42 assigns 80 official training engines to fitting and 20 to validation. Validation uses one seeded internal cutoff per engine. Sensor selection, median imputation, and scaling learn from fitting engines only. Every family is evaluated with snapshot and temporal features and with linear and 125-cycle piecewise training targets. Both evaluation splits use raw RUL. Each family's validation-selected candidate is refitted on all 100 official training engines before opening test data. Compare PHM totals within one split because PHM sums per-engine penalties.

Example notebooks [data understanding](notebooks/01_data_understanding.ipynb), [EDA](notebooks/02_exploratory_data_analysis.ipynb), and [baseline analysis](notebooks/03_baseline_modeling.ipynb) call the package or read its persisted results.

## Baseline Results

All four families selected piecewise supervision. Dummy selected snapshot features and the other families selected temporal features. MAE and RMSE are in cycles. The saved model bundle is the validation winner.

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

## Visualizations

![Validation and official test RMSE for the four baselines](artifacts/figures/FD001/model_comparison.png)

[Sensor degradation trajectories across three FD001 engines](artifacts/figures/FD001/sensor_trajectories.png). The reporting command produces 13 figures in `artifacts/figures/FD001/`, including sensor distributions, RUL correlation, residuals, actual versus predicted RUL, grouped feature importance, and signed per-engine errors.

## Project Structure

| Path | Contents |
| --- | --- |
| `configs/` | Data acquisition, training protocol, and reference constraints |
| `src/aeropredict/` | Ingestion, validation, features, regressors, metrics, and diagnostics |
| `scripts/` | Download, prepare, train, and generate figures |
| `notebooks/` | Executable data understanding, EDA, and baseline walkthroughs |
| `tests/` | Data, causal history, grouped splitting, scoring, and serialization checks |
| `data/`, `artifacts/` | Local source data, derived tables, models, and reports. Two figures are checked in as previews |
| `docs/`, `AGENTS.md` | Architecture, technical decisions, benchmark state, and handoff |

## Roadmap

First quantify split sensitivity and errors under different test-like cutoffs, then extend the benchmark to other regimes and compare sequence models. Later stages cover anomaly detection, explanation, streaming, and deployment. [Roadmap](docs/ROADMAP.md).

## Testing

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python -m nbconvert --to notebook --execute --output-dir=artifacts/notebooks "notebooks/*.ipynb"
```

Day 1 verification passed seven unit tests, ran all three notebooks, and validated all four NASA subsets. See the [handoff](docs/AGENT_HANDOFF.md) for a Windows pytest temporary directory workaround.

## Limitations

FD001 has one simulated operating regime and one failure mode. The 20 validation engines and seeded cutoff distribution can produce unstable model rankings. The 125-cycle cap is an experimental assumption. The results characterize a research and education prototype. Operational deployment in aviation would require real-world data, external validation, safety review, and certification.

## References

- [NASA Prognostics Center of Excellence dataset repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).
- [Saxena et al., Damage Propagation Modeling for Aircraft Engine Prognostics](https://ntrs.nasa.gov/citations/20090029214).
- [C-MAPSS sensor descriptions](https://pmc.ncbi.nlm.nih.gov/articles/PMC7038523/).
- [Example of a 125-cycle piecewise training label](https://www.mdpi.com/2226-4310/11/10/809).
