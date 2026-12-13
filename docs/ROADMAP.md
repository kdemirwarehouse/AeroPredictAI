# Roadmap

Group future work by the dependency needed to validate the next stage.

| Stage | Planned work | Evidence to proceed |
| --- | --- | --- |
| 2 · Benchmark robustness (done, FD001) | Multi-seed or GroupKFold validation, operating-condition handling for FD002/FD004, failure-mode comparison for FD003/FD004, and MLflow experiment tracking | Reproducible engine-level metrics and stable feature comparisons |
| 3 · Sequence and foundation models | PatchTST/Transformer (both run), conformal prediction intervals, FD001-to-FD003 transfer, zero-shot Chronos-2, TimesFM, and Moirai on a health index, and an analysis of why the CNN trails (LSTM, GRU, MLP, and CNN baselines already exist) | Fair comparison against Day 1, with consistent endpoint sampling and error analysis |
| 4 · Diagnostics | Anomaly detection (Isolation Forest and autoencoder done, ADR 017) and sensor fault robustness (done for GRU and XGBoost, ADR 018), engine-specific labels from degradation onset (tested, negative, ADR 019), a cost-based maintenance decision simulator (done, ADR 020), uncertainty and calibration, and explainable AI with SHAP | Documented labels or proxy tasks, false-positive rates, and attribution checks |
| 5 · Streaming prototype | FastAPI backend, Redis Streams, real-time sensor simulation, Streamlit dashboard, and AI agent integration | Replay tests, bounded latency, and provenance for predictions |
| 6 · Delivery | Docker, CI/CD, and Google Cloud deployment | Repeatable builds and operational checks for a research prototype |
