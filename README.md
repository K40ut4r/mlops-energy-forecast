# ⚡ Smart Energy Forecast

**Industrial energy consumption intelligence: facility-level grid import forecasting with a complete MLOps lifecycle.**

A manufacturing plant in Ireland (about 150 staff, continuous production) imports its electricity through one grid meter. This project forecasts that import every 15 minutes, **one hour ahead** for operations and **24 hours ahead** for planning. Forecasts are served through a REST API and a dashboard for energy and facility managers. Around the models runs the MLOps tooling that keeps them trustworthy: versioned data, validated batches, tracked experiments, a gated model registry, orchestration, CI/CD, monitoring and retraining.

> Data first, target definition second, model implementation third.

| | |
|---|---|
| **Data** | Flynn et al., *Data* 2026, 11(5), 101 · [doi:10.5281/zenodo.19180972](https://doi.org/10.5281/zenodo.19180972) · Hugging Face mirror `renumics/industrial-asset-level-electrical-energy-dataset`, pinned revision, CC BY 4.0 |
| **Target** | `mi_a` grid import, `energy_kwh_15m`, phase `ALL` (kWh per 15-minute window) |
| **Horizons** | `h1`: next hour (4 windows) · `d1`: next 24 hours (96 windows) |
| **Stack** | pandas · scikit-learn · XGBoost · Great Expectations · DVC · MLflow (tracking + registry) · Airflow · FastAPI · Streamlit · Prometheus · Grafana · Evidently · Docker · GitHub Actions · Ollama |

![Dashboard: day-ahead and next-hour forecasts against what really happened](docs/screenshots/dashboard.png)

## Results

Every model is compared on the same chronological split, and each period has exactly one job:

| Period | Dates (2025) | Used for |
|---|---|---|
| Initial training | 22 May – 31 Aug | fitting only |
| **Selection** | 1 Sep – 17 Oct | four expanding-window walk-forward folds: choose hyperparameters and the family |
| **Promotion** | 18 – 31 Oct | registry gates: beat persistence, and beat the current production configuration refitted on the same data |
| **Test** | 1 Nov – 31 Dec | scored once, **reported only**. No decision reads it. A test corrupts every test target and checks that all decisions stay identical |

The deployed model is the chosen configuration refitted on everything up to 31 October.

**Day ahead (`d1`)**, MAE in kWh per 15 min (mean level is about 68). WAPE is the share of energy missed; MASE is scaled by the in-sample error of "same value 24 h earlier":

| Model | Selection MAE | Promotion MAE | Test MAE | Test MAE, weeks without holidays | Test WAPE | Test MASE |
|---|---:|---:|---:|---:|---:|---:|
| Persistence (same time yesterday) | 21.52 | 21.64 | 20.63 | 20.40 | 30.4% | 1.01 |
| Seasonal naive (same time last week) | 12.94 | 11.05 | 19.50 | 15.33 | 28.7% | 0.95 |
| Linear regression | 14.79 | 11.42 | 15.10 | 12.63 | 22.2% | 0.74 |
| Random forest | 13.23 | 12.62 | 15.13 | 13.22 | 22.3% | 0.74 |
| XGBoost | 13.57 | 12.26 | 15.28 | 12.91 | 22.5% | 0.75 |
| **Ensemble (RF 0.5 + seasonal naive 0.5), deployed** | **11.67** | **10.82** | **16.04** | **12.88** | **23.6%** | **0.78** |

**Next hour (`h1`)**:

| Model | Selection MAE | Promotion MAE | Test MAE | Test WAPE | Test MASE |
|---|---:|---:|---:|---:|---:|
| Persistence (value one hour earlier) | 9.04 | 6.81 | 6.43 | 9.5% | 0.73 |
| Linear regression | 8.48 | 6.58 | 6.67 | 9.8% | 0.75 |
| Random forest | 7.97 | 6.10 | 6.69 | 9.9% | 0.75 |
| XGBoost | 7.94 | 5.97 | 6.72 | 9.9% | 0.76 |
| **Ensemble (XGBoost 0.7 + persistence 0.3), deployed** | **7.82** | **5.96** | **6.40** | **9.4%** | **0.72** |

What the numbers say:
- **Day ahead, learning pays.** The deployed model is 22% better than persistence and 18% better than last week's profile on test.
- **The test set is not used to pick the winner.** On test, the single learned models (15.1 to 15.3) do slightly better than the deployed ensemble (16.0). Choosing one of them now would mean selecting on test, which is the bias this protocol exists to prevent. The gap is reported as it is.
- **Next hour, persistence is very hard to beat** (autocorrelation 0.91 at one hour). On test the deployed ensemble only matches it (6.40 vs 6.43). Its advantage is clear on validation and promotion, not on November–December.
- **One forecast origin, the best model per lead time.** Every point of a curve uses only data up to the origin. The first hour of a 24-hour curve comes from the 1-hour model, and the rest from the 24-hour model. This lowers the error of those first four windows from about 16 to about 6.4 kWh. Each API point says which model produced it (`model`, `lead`).
- **Christmas is out of distribution.** The shutdown from 24 to 31 December never appears in training, so test MAE is reported with and without holiday weeks. The model's error nearly doubles there (+91%); monitoring catches it and asks for a retrain.
- **API latency**: P95 around 0.1 s per forecast, against a target of under 2 s.
- **LSTM was not used**: tree models perform about the same as linear regression on 20k rows, so the data doesn't justify a deep model (see the [model card](docs/model_card.md)).

## Architecture

```mermaid
flowchart LR
    HF[(Hugging Face<br/>pinned revision)] -->|sha256-checked| ING[ingest]
    ING --> VAL[validate<br/>Great Expectations]
    VAL --> CLN[clean<br/>reliability, faults, gaps]
    CLN --> EDA[eda]
    CLN --> FEAT[features<br/>leakage-free, h1 / d1]
    FEAT --> TRAIN[train<br/>walk-forward CV<br/>6 model families]
    TRAIN -->|runs, metrics, figures| MLF[(MLflow<br/>tracking)]
    TRAIN -->|staging → gate → production| REG[(MLflow<br/>registry)]
    TRAIN -->|export| MOD[(models/<br/>DVC)]
    REG --> API[FastAPI]
    MOD -. fallback: hybrid inference .-> API
    API --> DASH[Streamlit dashboard]
    OLL[Ollama<br/>qwen3.5:4b] --> DASH
    API -->|/metrics| PROM[Prometheus] --> GRAF[Grafana]
    FEAT --> MON[monitor<br/>Evidently drift +<br/>accuracy check]
    MOD --> MON
    MON -->|retrain?| AIR[Airflow<br/>monitoring DAG] -->|trigger| TRAINDAG[Airflow<br/>training DAG]
```

The same stage functions (`src/energy_forecast/pipeline.py`) are called by **DVC** (`dvc repro`), **Airflow** (the two DAGs) and the **CLI** (`energy-forecast <stage>`). All three run exactly the same pipeline.

## Quick start (Windows, no Docker needed)

```powershell
conda create -y -n energy python=3.12
conda activate energy
pip install -e ".[ml,api,dashboard,dev]"
dvc repro                     # download (80 MB, checksum-verified) -> validate -> clean -> eda -> features -> train -> monitor
```

Then, in two terminals:

```powershell
uvicorn energy_forecast.api.main:app --factory --port 8000
```

```powershell
streamlit run dashboard/app.py
```

- API docs: http://localhost:8000/docs
- Dashboard: http://localhost:8501. It uses the API and falls back to local inference if the API isn't running.
- MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`, then http://localhost:5000.
- Assistant: install [Ollama](https://ollama.com), then run `ollama pull qwen3.5:4b`. phi4-mini is the fallback.

Example request:

```powershell
curl "http://localhost:8000/forecast?horizon=d1&as_of=2025-12-12T07:45:00"
```

The dataset ends on 31 December 2025, so `as_of` replays the forecast that would have been made at any past moment. The dashboard overlays what really happened next.

## Full stack with Docker

```powershell
dvc pull                      # or dvc repro
docker compose up -d --build
```

| Service | URL |
|---|---|
| API | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |
| MLflow | http://localhost:5000 |
| Airflow | http://localhost:8080 (user `admin`, password in `airflow/simple_auth_manager_passwords.json.generated`, git-ignored) |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (`admin`/`admin`, dashboard *Smart Energy Forecast*) |

In Docker, Airflow trains against the MLflow server. The API serves the registry's `production` model when there is one, and otherwise the DVC export in `models/`: that's hybrid inference.

### Screenshots of the running stack

Captured from `docker compose up` on the real data (30 Dec 2026).

**Airflow: training DAG.** A successful run of all six stages, from ingestion to monitoring:

![Airflow training DAG run, all tasks successful](docs/screenshots/airflow_training.png)
![Airflow training DAG graph](docs/screenshots/airflow_training_graph.png)

**Airflow: monitoring DAG and the feedback loop.** Drift was detected, so `decide` took the `trigger_retraining` branch, which started the training DAG:

![Airflow monitoring DAG: drift detected, retraining triggered](docs/screenshots/airflow_monitoring_graph.png)

**MLflow: comparing the six day-ahead model families.** Persistence, seasonal naive, linear regression, random forest, XGBoost and the ensemble, from one training run:

![MLflow run comparison, parallel coordinates](docs/screenshots/mlflow_compare.png)
![MLflow run comparison, metrics table](docs/screenshots/mlflow_compare_metrics.png)

**MLflow Model Registry.** Each version carries its configuration, promotion and test scores and lineage tags (data revision, feature hash). The `production` alias is the one the API serves:

![MLflow registry: energy-forecast-d1 versions](docs/screenshots/mlflow_models.png)

**Grafana.** Production version, retraining signal, Evidently drift share, request rate, P95 latency, forecasts served:

![Grafana dashboard Smart Energy Forecast](docs/screenshots/grafana.png)

**Prometheus** (API request rate by endpoint) and the **FastAPI** contract:

![Prometheus query of the API request rate](docs/screenshots/prometheus.png)
![FastAPI Swagger UI](docs/screenshots/api_docs.png)

## The MLOps lifecycle, phase by phase

| Phase | Where |
|---|---|
| 1. Framing: users, FR/NFR, KPIs | [docs/requirements.md](docs/requirements.md) |
| 2. Data: ingestion, EDA, cleaning, features, DVC | `data/`, [data card](docs/data_card.md), `dvc.yaml`, `reports/eda/` |
| 3. Experiments, tuning, tracking | `models/train.py`, MLflow experiment `smart-energy-forecast` |
| 4. Orchestration | `airflow/dags/energy_forecast_dags.py` (training and monitoring DAGs) |
| 5. Validation and quality | Great Expectations suites, strict API payload contract, 88 pytest tests (97% coverage), pre-commit (Black, isort, Flake8, MyPy), registry gates on a promotion window |
| 6. CI/CD and serving | `.github/workflows/ci.yml`, `continuous-training.yml`, FastAPI, Docker |
| 7. Monitoring | Prometheus metrics, Grafana dashboard, Evidently drift (PSI), accuracy degradation check: **historical monitoring and forecast replay** (see Limitations) |
| 8. Governance and feedback | lineage tags on every model version, retrain decision, monitoring DAG that triggers retraining |

[docs/report_guide.md](docs/report_guide.md) maps every section the report requires to the file, figure or command that supports it.

## Project layout

```
params.yaml              all settings (DVC-tracked parameters)
dvc.yaml / dvc.lock      reproducible pipeline
src/energy_forecast/
  data/                  ingest (sha256), load (star schema), validate (GE), clean
  features/build.py      leakage-free lags, rolling stats, calendar, Irish holidays
  models/                split (walk-forward), estimators, metrics, train, registry
  serving/forecaster.py  hybrid model loading and forecast curves
  monitoring/drift.py    Evidently drift, degradation, retrain decision
  api/main.py            FastAPI + Prometheus metrics
  assistant/             Ollama client and computed facts
  eda.py, pipeline.py, cli.py, synthetic.py
dashboard/app.py         Streamlit dashboard (EN/FR)
airflow/dags/            training and monitoring DAGs
monitoring/              Prometheus config, Grafana provisioning and dashboard
docker/, docker-compose.yml
tests/                   unit, leakage, split, pipeline, API and DAG tests
reports/                 metrics, figures, validation and monitoring outputs (git)
```

## Tests and quality

```powershell
pytest --cov                  # 88 tests, coverage gate 80% (currently 97%)
pre-commit run -a             # Black, isort, Flake8, MyPy and file hygiene
```

The tests run the real pipeline on a synthetic dataset in the same star-schema format (`energy_forecast.synthetic`), so CI never needs the download. They include the classic ML-bug tests: future values that must not change past features, a shuffled split that would leak, and the loader picking only the target meter.

## Limitations and roadmap

This is a portfolio project on a **historical** dataset, and some parts are honestly not production yet:

- **Monitoring is historical.** The dataset ends on 31 December 2025. Drift and accuracy checks replay past periods, so this is *historical monitoring and forecast replay*, not live monitoring. A production version would log every served prediction (`prediction_id`, `forecast_origin`, `target_timestamp`, `predicted_kwh`, `model_version`, `horizon`), join the actual measurements when they arrive, and track the real error by model version and horizon. Champion/challenger promotion would then run on those newly labelled observations.
- **Lead times 5 to 96 share one model.** A day-ahead curve uses the 24-hour model from the second hour on. More horizon buckets (for example 4 h and 12 h) would only need new entries in `params.yaml`.
- **Deployment defaults are for local development.** Grafana falls back to `admin`, the API key is optional, MLflow uses SQLite and local artifact storage, and every port is exposed. Production would need secrets from a secret manager, mandatory authentication behind a TLS reverse proxy, PostgreSQL and object storage for MLflow, separate dev/staging/prod configurations, and automatic rollback when a new deployment fails its checks.
- **No explainability yet.** Next steps: feature importance and SHAP for the tree models, plus error analysis by hour, weekday and unusual periods.
- **Data limits.** About seven months of target history, no weather or production-schedule data, and the Christmas shutdown appears only in the test period.

## Scope

In scope: facility-level forecasting, baseline comparison, monitoring and retraining. Out of scope (spec exclusions): machine-level predictions, equipment control, real-time PLC/SCADA integration, cost-savings estimates, and anomaly detection (planned as a later phase).

## Citation

Flynn et al., *Data* 2026, 11(5), 101. doi:10.3390/data11050101. Dataset: doi:10.5281/zenodo.19180972, licensed CC BY 4.0.

---

Kaoutar MEZOUAHI · ISMAGI, AI Engineering (CI2) · MLOps project
