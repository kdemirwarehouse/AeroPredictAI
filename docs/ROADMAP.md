# Roadmap

Group future work by the dependency needed to validate the next stage.

| Stage | Planned work | Evidence to proceed |
| --- | --- | --- |
| 2 · Benchmark robustness | Multi-seed or GroupKFold validation, operating-condition handling for FD002/FD004, failure-mode comparison for FD003/FD004, and MLflow experiment tracking | Reproducible engine-level metrics and stable feature comparisons |
| 3 · Sequence baselines | Advanced time-series modeling with LSTM, GRU, Temporal CNN, PatchTST, and time-series foundation models | Fair comparison against Day 1, with consistent endpoint sampling and error analysis |
| 4 · Diagnostics | Anomaly detection, uncertainty and calibration, and explainable AI with SHAP | Documented labels or proxy tasks, false-positive rates, and attribution checks |
| 5 · Streaming prototype | FastAPI backend, Redis Streams, real-time sensor simulation, Streamlit dashboard, and AI agent integration | Replay tests, bounded latency, and provenance for predictions |
| 6 · Delivery | Docker, CI/CD, and Google Cloud deployment | Repeatable builds and operational checks for a research prototype |
