# AeroPredict AI agent guide

Before editing, read this file, [project state](docs/PROJECT_STATE.md), [decisions](docs/DECISIONS.md), and [handoff](docs/AGENT_HANDOFF.md). Check Git status and remote before starting. Preserve existing work and coordinate with other agents before editing overlapping files.

## Project and scope

AeroPredict AI studies whether simulated turbofan sensor histories can predict remaining useful life early enough to inform maintenance research. Day 1 establishes a reproducible FD001 benchmark. See the [roadmap](docs/ROADMAP.md) for time-series modeling, anomaly detection, and deployment. Simulated data, one FD001 regime, and a single 20-engine validation split limit generalization. The validation cutoffs omit short-RUL examples covered by the official test. The project is a research and education prototype.

## Architecture and conventions

- `src/aeropredict` owns typed, documented domain logic. `scripts` owns command entry points, `configs` owns experiment settings, and `notebooks` explains and calls package logic.
- `tests` owns behavior checks. `docs` owns technical decisions and continuity. `data` and `artifacts` hold local inputs and generated outputs.
- Use Python 3.12 for the reference run, a virtual environment, and `python -m pip install -e '.[dev]'`. Run `python -m ruff check .`, `python -m ruff format --check .`, and `python -m pytest` before marking work ready.
- Write code, technical docs, and Conventional Commits in English. Make focused commits after checks and follow the user's authorization for pushes. Review staged changes. Keep credentials out of files and history. Load serialized models only from trusted runs.

## Data and evaluation rules

- Keep NASA raw observations immutable and local. Record source provenance. Keep weights and bulk outputs out of Git.
- Split engines within the official training file. Numeric identifiers are local to their official split. Fit imputation, scaling, and feature selection on fitting engines only.
- Compute features within one engine using current and historical observations. Derive training labels from complete run-to-failure histories. Use NASA terminal labels for official test scoring. Freeze choices on validation before evaluating the official test set. Every time an official test set is opened, add one row to [the test ledger](docs/TEST_LEDGER.md) in the same commit as the result (date, ADR, purpose, models opened, result file, outcome), including runs that failed or were rejected.

## Definition of done

Verify the requested outcome through its normal entry point, run relevant tests, record commands and limitations, and refresh the state and handoff. Update decisions and changelog when behavior changes. Report incomplete work explicitly.

## Branch and PR workflow

`main` is protected by a GitHub ruleset: no direct pushes, no force pushes, no deletion, and changes enter only through pull requests. The repository owner merges manually.

These rules apply to every coding agent (Claude Code, Codex, or any other). Tool-specific guards such as .claude/settings.json do not cover other tools, so the rules themselves are binding.

- Start each task from an up-to-date `main` (`git checkout main && git pull`) and open a new branch: `feat/...`, `fix/...`, `docs/...`, or `chore/...` (for example `feat/day2-benchmark-card`).
- Make small, focused commits and push the branch after every commit.
- When the work is finished and the checks pass, open a pull request with `gh pr create`. Describe what changed, the commands you ran, and the limitations.
- Never merge a pull request, enable auto-merge, or push directly to `main`. Only the repository owner merges.
- `.claude/settings.json` denies merge commands and pushes to `main` as a technical guard.
- A PR is ready only when the CI test job passes.
