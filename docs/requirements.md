# Phase 1: framing and requirements

**System**: Smart Energy Forecast, industrial energy consumption intelligence.
**Context**: one manufacturing facility, monitored as a whole (not machine by machine).
**Task**: time-series forecasting of grid electricity import.
**Users**: energy managers and facility managers.

## Functional requirements

| ID | Requirement | Priority | Implementation | Status |
|---|---|---|---|---|
| FR-01 | Ingest the facility's 15-minute energy data | P0 | `data/ingest.py`: pinned Hugging Face revision, SHA-256 per file | ✅ |
| FR-02 | Validate the schema of every batch | P0 | `data/validate.py`: GE suites `raw`, `clean`, `features`; pydantic on API payloads | ✅ |
| FR-03 | Clean the data (gaps, unreliable windows, meter faults) | P0 | `data/clean.py`: five statuses, no interpolation | ✅ |
| FR-04 | Engineer features | P0 | `features/build.py`: lags ≥ horizon, rolling stats, calendar, Irish holidays | ✅ |
| FR-05 | Forecast consumption | P0 | `h1` (1 h) and `d1` (24 h) direct models | ✅ |
| FR-06 | Report accuracy metrics | P0 | MAE, RMSE, sMAPE, WAPE, MASE, R², latency, size, in MLflow and `reports/metrics/` | ✅ |
| FR-07 | Compare against baselines | P0 | persistence and seasonal naive in every run; the registry gate requires beating persistence on a promotion window (never on test) | ✅ |
| FR-08 | Anomaly detection | P1 | out of current scope (design decision) | ⏸ |
| FR-09 | REST API | P0 | FastAPI: `/forecast` (GET replay, POST payload), `/history`, `/monitoring`, `/health`, `/metrics` | ✅ |
| FR-10 | Dashboard | P0 | Streamlit, EN/FR: forecast, models, data quality, monitoring, assistant | ✅ |
| FR-11 | Experiment tracking | P0 | MLflow: parent run per horizon, run per family, nested run per trial | ✅ |
| FR-12 | Model versioning | P0 | MLflow registry, `staging` and `production` aliases, DVC export | ✅ |
| FR-13 | Pipeline automation | P0 | `dvc repro`, Airflow DAGs, GitHub Actions continuous training | ✅ |
| FR-14 | Monitoring | P0 | Prometheus + Grafana (service), Evidently + accuracy check (model) | ✅ |
| FR-15 | Retraining | P2 | `retrain_decision.json` → Airflow monitoring DAG triggers the training DAG | ✅ |

## Non-functional requirements and targets

| Target | Measured |
|---|---|
| API P95 latency < 2 s | 79 ms in process, 100 ms over HTTP (`scripts/deployment_test.py`) |
| Test coverage ≥ 80% | 97% (88 tests) |
| 100% of batches schema-checked | every stage validates its input or output; the API validates payloads |
| Every registered model linked to its run | `run_id`, git commit, features SHA-256 and data revision tags on each version, checked by a test |
| Reproducibility | `params.yaml` + `dvc.lock` + pinned data revision; fixed seeds |
| Portability | Docker images; CI on Linux; local development on Windows |

There is no arbitrary accuracy target. The bar is the baseline: a model is deployed only if it beats persistence on held-out data.

## Exclusions

Machine-level predictions, equipment control, real-time PLC/SCADA integration, cost-savings calculations. The assistant's prompt also forbids equipment instructions and savings estimates.
