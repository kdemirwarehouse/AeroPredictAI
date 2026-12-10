# Architecture decision records

## ADR 001 · Python package and local artifacts

- **Context**. Experiments must be repeatable through both notebooks and scripts.
- **Decision**. Use a `src`-layout Python package, editable installs, and checked-in configuration. Keep raw data, generated metrics, and weights local.
- **Alternatives**. Notebook-only workflows and an experiment tracking service.
- **Rationale**. Scripts, notebooks and tests share the same implementation.
- **Trade-offs**. Workstations install the package and regenerate local outputs.
- **Status**. Accepted.

## ADR 002 · Immutable C-MAPSS source

- **Context**. Three files per subset define the observation and label relationship. Hosts and access methods may behave differently.
- **Decision**. Prefer NASA-linked sources, verify the inner ZIP against a known SHA-256, persist source and file digests, and support checksum-verified manual archives. Count engines from the actual files.
- **Alternatives**. Vendored data and a third-party repackaged CSV.
- **Rationale**. Verified source bytes preserve the benchmark and its exact row ordering.
- **Trade-offs**. Download availability depends on external hosts and access paths. Changes to archive contents require deliberate verification.
- **Status**. Accepted.

## ADR 003 · Engine-level validation at simulated observation cutoffs

- **Context**. Consecutive observations share engine identity and future failure offsets. True official test trajectories are truncated.
- **Decision**. Use seeded GroupShuffleSplit on the official training engines. At validation time score one seeded cutoff per engine between 35% and 75% of complete lifetime. Use the uncapped failure distance as validation truth.
- **Alternatives**. Row-wise splitting, GroupKFold, and scoring every validation cycle.
- **Rationale**. An engine-disjoint holdout avoids memorizing its history. Nonterminal validation targets reflect the official one-observation-per-engine task and give engines equal weight.
- **Trade-offs**. Twenty validation engines give a noisy estimate. Cutoffs derived from a fraction of known lifetime have a different RUL distribution from NASA's test cutoffs. The future lifetime is used only to define validation observations and supervised labels.
- **Status**. Accepted for Day 1. Multi-seed grouped evaluation comes next.

## ADR 004 · Causal sensor features and explicit target ablation

- **Context**. Early-life measurements can hide the distance to failure, and sensors have heterogeneous units and resolution.
- **Decision**. Compare linear RUL with a 125-cycle piecewise training cap and snapshot with temporal features. Keep common uncapped validation and test targets. Fit sensor filtering on the fitting engines using one unique value or near-constant spread and modal share.
- **Alternatives**. A fixed published sensor drop list, standardizing before selection, and model inputs normalized by complete lifetime.
- **Rationale**. The 125-cycle plateau is a documented C-MAPSS baseline choice. Both target definitions face identical scoring labels. Modal share protects small-scale sensors from elimination solely because their raw standard deviation is small. [Example cap in C-MAPSS literature](https://www.mdpi.com/2226-4310/11/10/809).
- **Trade-offs**. The cap is a modeling assumption and can lead to early-life bias. Sensor removal is dataset- and fitting-split-specific. Feature permutation is affected by redundancy.
- **Status**. Accepted.

## ADR 005 · Selection, refit, and release

- **Context**. A reusable baseline must preserve its evaluation boundary and preprocessing.
- **Decision**. Rank by validation RMSE, use PHM as the secondary criterion, refit one variant per family, and persist the validation winner with its full preprocessing. Check its loaded predictions against scored predictions.
- **Alternatives**. Selecting by PHM alone, selecting on the official test set, and saving bare estimator weights.
- **Rationale**. The endpoint RMSE comparison is interpretable in cycles and the secondary score exposes asymmetric risk. The trained estimator and preprocessing remain coupled.
- **Trade-offs**. Optimizing RMSE does not guarantee the lowest PHM cost. Joblib bundles depend on the recorded versions and should come from trusted runs.
- **Status**. Accepted.
