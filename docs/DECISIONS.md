# Architecture decision records

## ADR 001 · Python package and local artifacts

- **Context**. Experiments must be repeatable through both notebooks and scripts.
- **Decision**. Use a `src`-layout Python package, editable installs, and checked-in configuration. Keep raw data and generated artifacts local.
- **Alternatives**. Notebook-only workflows and an experiment tracking service.
- **Rationale**. A package supports direct unit testing and gives notebooks and scripts the same implementation.
- **Trade-offs**. Workstations must install the package and regenerate artifacts.
- **Status**. Accepted.
