# Report guide: where each required section finds its evidence

This maps the project brief (8 MLOps phases, a report of at least 20 pages) to files, figures and commands in this repository.

| Report section | Evidence | Figure / command |
|---|---|---|
| 1. Introduction and problem | `docs/requirements.md` | context, users, exclusions |
| 2. Framing: FR/NFR, KPIs | `docs/requirements.md` | FR-01..15 table with status |
| 3. Data: source, star schema, target choice | `docs/data_card.md` | `reports/eda/asset_coverage.png` |
| 4. EDA | `reports/eda/eda_summary.json` | `daily_import.png`, `profile_by_hour.png`, `autocorrelation.png`, `target_distribution.png` |
| 5. Validation and cleaning | `reports/validation/*.json`, `reports/data/clean_summary.json` | Great Expectations results |
| 6. Features and leakage prevention | `src/energy_forecast/features/build.py`, `tests/test_features_split.py` | lag rule: lags ≥ horizon |
| 7. Data versioning | `dvc.yaml`, `dvc.lock` | `dvc dag`, `dvc metrics show` |
| 8. Experiments and tuning | MLflow experiment `smart-energy-forecast` | `docs/screenshots/mlflow_compare*.png` |
| 9. Results and model selection | `reports/model_comparison_{h1,d1}.csv`, `docs/model_card.md` | `reports/figures/*_model_comparison.png`, `*_forecast_vs_actual.png` |
| 10. Registry and governance | `models/registry.py`, MLflow Models page | `docs/screenshots/mlflow_models.png`: aliases, lineage tags |
| 11. Orchestration | `airflow/dags/energy_forecast_dags.py` | `docs/screenshots/airflow_training*.png` |
| 12. Tests and code quality | `tests/`, `.pre-commit-config.yaml` | `pytest --cov`, `pre-commit run -a` |
| 13. CI/CD | `.github/workflows/ci.yml`, `continuous-training.yml` | GitHub Actions run page |
| 14. Containerisation and serving | `docker/`, `docker-compose.yml`, `api/main.py` | `docs/screenshots/api_docs.png`, `scripts/deployment_test.py` |
| 15. Hybrid inference | `serving/forecaster.py` (`MODEL_SOURCE=auto/registry/local`) | `dvc checkout` / `dvc pull` → `models/` |
| 16. Dashboard and assistant | `dashboard/app.py`, `docs/assistant.md` | `docs/screenshots/dashboard.png`, LLM benchmark |
| 17. Monitoring | `monitoring/`, `monitoring/drift.py` | `docs/screenshots/grafana.png`, `prometheus.png`, `reports/monitoring/drift_timeline.png`, `drift_report.html` |
| 18. Feedback loop and retraining | `reports/monitoring/retrain_decision.json` | `docs/screenshots/airflow_monitoring_graph.png`: monitoring DAG → training DAG |
| 19. Limitations and future work | `docs/model_card.md`, `docs/data_card.md` | weather data, anomaly detection (FR-08), more history |
| 20. Conclusion | README "Results" | |

## Useful commands for screenshots

```powershell
dvc dag
dvc metrics show
mlflow ui --backend-store-uri sqlite:///mlflow.db
pytest --cov
pre-commit run -a
```
