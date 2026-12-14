# Roadmap

| Day | Status | Scope |
| --- | --- | --- |
| 1 | Complete | Reproducible FD001 baseline, causal features, data audit, and saved model bundle. |
| 2 | Complete | Repeated grouped CV, sequence models, and a frozen GRU selection before official scoring. |
| 3 | Complete | CNN diagnosis, Transformer and PatchTST, M1 conformal intervals, FD003 transfer, zero-shot v1/v2, and FD002/FD004 operating-condition normalization. |
| 4 | Complete | M4 calibration, anomaly warnings, sensor fault tests, onset-based labels, and a maintenance simulator. |
| 5 | Complete | SHAP faithfulness and fault attribution, cost and planning-time rankings, and bilingual decision cards. |
| 6 | Planned | Track experiments in MLflow, tune CNN, Transformer, and GRU with Optuna, and register a versioned model bundle with calibration and provenance. |
| 7 | Planned | Serve the registered bundle with FastAPI. Replay simulated engine histories through Redis Streams and test causal predictions, warning states, response latency, and the versioned decision-explanation schema. |
| 8 | Planned | Build a Streamlit dashboard for replay, RUL intervals, sensor checks, warnings, and maintenance decisions. Verify that the displayed values match the API response. |
| 9 | Planned | Integrate an agent that interprets the structured explanations, distinguishes point triggers from warning fallbacks, and cites the evidence and confidence returned by the API. |
| 10 | Planned | Package with Docker, add CI/CD and replay smoke checks, and deploy the research prototype to Google Cloud. Verify repeatable builds, configuration, and rollback. |

## Day 6 priorities

- Import available ADR 006–023 experiment metadata and saved result summaries into MLflow without rerunning them. At minimum, track new runs with their code revision, subset, fold and seed identifiers, parameters, metrics, and artifact provenance.
- Use an engine-grouped tuning protocol for the CNN, Transformer, and GRU. Define the Optuna search space, budget, and selection rule in advance. Register versioned checkpoints and calibration with their validation metrics and keep the ADR 008 GRU as the reference.
- Review the cost observations from ADR 022. No family qualified for reselection at the primary L = 10 and ratio 10 setting. Random Forest was closest at that setting, XGBoost led at L = 5 and 30, and LSTM led at L = 20. Treat those rankings as inputs for a prospective comparison with a defined planning time and paired cost criterion. [ADR 022](DECISIONS.md#adr-022--cost-based-model-ranking-and-planning-time-sensitivity).
- Track 30–80 RUL error and coverage as explicit diagnostics. Define separate studies for longer, slower sensor drift and uncertainty as a distinct policy signal. With fixed calibration, M4 width is determined by the point estimate and the lower-bound trigger in ADR 020 supplies the same ordering. Test whether a measure of uncertainty with information beyond the point estimate improves decisions. [ADR 016](DECISIONS.md#adr-016--conformal-intervals-v2-narrower-near-failure), [ADR 018](DECISIONS.md#adr-018--sensor-fault-robustness), [ADR 020](DECISIONS.md#adr-020--maintenance-decision-simulator).

See the [Day 6 starting point](AGENT_HANDOFF.md#day-6-starting-point) for the existing artifacts and evaluation rules.
