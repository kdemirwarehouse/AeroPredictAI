# Changelog

## Unreleased

- Enforced a PR-only agent workflow: documented it in `AGENTS.md`, added `CLAUDE.md`, and denied merge and protected-branch push commands in `.claude/settings.json`.

## 2026-12-11 · Day 2

- Added repeated GroupKFold (5 folds x 3 seeds) and seeded multi-cutoff validation sampling over true RUL 5–200, with a `protocol` section in `configs/training.yaml` and a selectable `day1_holdout` protocol.
- Added `aeropredict.evaluation.cross_validation`, `scripts/evaluate_cv.py`, and cutoff-level predictions, fold metrics, summaries, and RUL-band errors under `artifacts/metrics/FD001/`.
- Added tests for engine disjointness, once-per-repeat validation, cutoff range, and causal features. Recorded ADR 006. The official test set was not used.

## 2026-12-10 · Day 1

- Established package metadata, dependency groups, ignore rules, code license, and agent collaboration workflow.
- Added checksum-verified NASA C-MAPSS acquisition, schema and trajectory audits, and verified train/test label preparation for FD001–FD004.
- Implemented causal time-series features and benchmarked Dummy, Linear Regression, Random Forest, and XGBoost on FD001 with grouped validation and official endpoint scoring.
- Added three executable notebooks, thirteen EDA and evaluation figures, and a reloadable model bundle with feature metadata.
- Recorded measured results, source provenance, reference environment, limitations, and next-stage priorities.
