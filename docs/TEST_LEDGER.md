# Official test ledger

Every time an official NASA test set (`test_FDxxx.txt` with its `RUL_FDxxx.txt` labels) is scored, one row is added here, in the same commit as the result. The rule is in [AGENTS.md](../AGENTS.md). Opening the test means producing any metric or prediction file from the official test endpoints. Choices must be frozen on cross-validation before a row is written, and a test result never changes the choice.

## FD001

| # | Date | ADR | Purpose | Models opened | Result file | Outcome |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | 2026-12-10 | [005](DECISIONS.md) | Day 1 baseline: score the four baseline families chosen on the single 20-engine validation split | Linear Regression (selected on validation), XGBoost, Random Forest, Dummy; all temporal piecewise | `artifacts/metrics/FD001/official_test_metrics.csv`, `official_test_predictions.csv` | Linear 19.87 RMSE, XGBoost 15.58, RF 17.34, Dummy 43.07. XGBoost beat the validation pick, which motivated ADR 006. |
| 2 | 2026-12-11 | [008](DECISIONS.md) | Day 2 final: first attempt, refit of each family's best CV variant on all 100 training engines and scoring | GRU (selected), LSTM, MLP, CNN, XGBoost, RF, Linear | none written | **Invalid, no result.** Stopped at the bundle reload check (float32 difference of 1e-5 against a 1e-6 tolerance) before any metric was written. |
| 3 | 2026-12-11 | [008](DECISIONS.md) | Day 2 final: second attempt | same models | `artifacts/metrics/FD001/rejected_misaligned_run/` (kept for the record; log `final_attempt1.jsonl`) | **Invalid.** A label merge reset the index, so predictions and labels were misaligned (XGBoost RMSE 64 against 15.58 on Day 1). Rejected before use. |
| 4 | 2026-12-11 | [008](DECISIONS.md) | Day 2 final: third attempt, after fixing the row selection and adding an alignment assertion | same models, three seeds (42, 43, 44) for deep models | `artifacts/metrics/FD001/day2_official_test_metrics.csv`, `day2_official_test_predictions.csv`, `day2_final.json`, `day2_seed_spread.csv` | **The reported run.** GRU 15.19 RMSE, LSTM 14.56, MLP 15.09, XGBoost 15.58, RF 17.34, Linear 19.87, CNN 20.40. Linear, RF, and XGBoost match Day 1 exactly. The selection (GRU) was frozen earlier and not changed. |
| 5 | 2026-12-12 | [011](DECISIONS.md) | Conformal intervals: score the CV-selected method once | GRU only (Day 2 three-seed predictions from run 4, no new model run), method M1 symmetric | `artifacts/metrics/FD001/day3_conformal_test.json`, `day3_conformal_test_intervals.csv` | 91.0% coverage at the 90% level, 85.0% at 80%; width 56.7 and 44.2. 30–80 band under-covered; near failure the interval is about 47 cycles wide. |
| 6 | 2026-12-13 | [016](DECISIONS.md) | Conformal intervals v2: score the CV-selected challenger once (M1 was replaced) | GRU only (Day 2 three-seed predictions from run 4, no new model run), method M4 normalized | `artifacts/metrics/FD001/day4_conformal_test.json`, `day4_conformal_test_intervals.csv` | 92.0% coverage at 90%, 84.0% at 80%; width 53.9 and 43.1. RUL 0–30 width 17.4 at 90% (M1: 47.3) with 100% coverage; 30–80 band under-covered (75.0% at 90%, 60.0% at 80%, 20 engines). |

Runs 2 to 4 are one task that scored the same frozen models three times; the first two produced no usable result and influenced no choice. Runs 5 and 6 reuse the test predictions of run 4 and refit nothing.

## Other subsets

FD002, FD003, and FD004 official tests have never been opened (FD003 transfer in ADR 012 and the operating-condition study in ADR 015 used training files only). No rows.
