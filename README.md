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

## Results

Every model is compared on the same chronological split. Choices are made by **walk-forward validation** (four expanding-window folds over September and October). The **test** months (November and December 2025) are scored once, at the end.

**Day ahead (`d1`)**, MAE in kWh per 15 min (mean level is about 68):

| Model | Validation MAE | Test MAE | Test MAE, weeks without holidays | Test R² |
|---|---:|---:|---:|---:|
| Persistence (same time yesterday) | 21.54 | 20.63 | 20.40 | 0.24 |
| Seasonal naive (same time last week) | 12.51 | 19.50 | 15.33 | 0.26 |
| Linear regression | 14.21 | 15.10 | 12.63 | 0.62 |
| Random forest | 13.36 | 15.58 | 13.56 | 0.59 |
| XGBoost | 13.76 | 14.86 | 12.44 | 0.62 |
| **Ensemble (RF + seasonal naive), deployed** | **11.51** | **16.22** | **13.00** | 0.52 |

**Next hour (`h1`)**:

| Model | Validation MAE | Test MAE | Test R² |
|---|---:|---:|---:|
| Persistence (value one hour earlier) | 8.53 | 6.43 | 0.91 |
| Linear regression | 8.06 | 6.67 | 0.92 |
| Random forest | 7.53 | 6.69 | 0.92 |
| XGBoost | 7.55 | 6.72 | 0.92 |
| **Ensemble (RF + persistence), deployed** | **7.47** | **6.38** | **0.93** |

What the numbers say:
- **Day ahead, learning pays.** The deployed model is 17% better than the best baseline on test, and 15% better on regular weeks.
- **Next hour, persistence is very hard to beat** (autocorrelation 0.91 at one hour). Every single model lost to it on test. Only the ensemble beat it, by 0.8%.
- **The registry gate prevents regressions.** In an earlier run, XGBoost won on validation but lost to persistence on test. The gate registered persistence instead.
- **Christmas is out of distribution.** The shutdown from 24 to 31 December never appears in training, so test MAE is reported with and without holiday weeks. The model's error doubles there, monitoring catches it, and it asks for a retrain.
- **API latency**: P95 of 79 to 100 ms per forecast, against a target of under 2 s.
- **LSTM was not used**: tree models are already on par with linear regression on 20k rows, so the data doesn't justify a deep model (see the [model card](docs/model_card.md)).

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
| Airflow | http://localhost:8080 (user `admin`, password in `airflow/standalone_admin_password.txt`) |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (`admin`/`admin`, dashboard *Smart Energy Forecast*) |

In Docker, Airflow trains against the MLflow server. The API serves the registry's `production` model when there is one, and otherwise the DVC export in `models/`: that's hybrid inference.

## The MLOps lifecycle, phase by phase

| Phase | Where |
|---|---|
| 1. Framing: users, FR/NFR, KPIs | [docs/requirements.md](docs/requirements.md) |
| 2. Data: ingestion, EDA, cleaning, features, DVC | `data/`, [data card](docs/data_card.md), `dvc.yaml`, `reports/eda/` |
| 3. Experiments, tuning, tracking | `models/train.py`, MLflow experiment `smart-energy-forecast` |
| 4. Orchestration | `airflow/dags/energy_forecast_dags.py` (training and monitoring DAGs) |
| 5. Validation and quality | Great Expectations suites, 69 pytest tests (97% coverage), pre-commit (Black, isort, Flake8, MyPy), registry gate |
| 6. CI/CD and serving | `.github/workflows/ci.yml`, `continuous-training.yml`, FastAPI, Docker |
| 7. Monitoring | Prometheus metrics, Grafana dashboard, Evidently drift (PSI), accuracy degradation check |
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
pytest --cov                  # 69 tests, coverage gate 80% (currently 97%)
pre-commit run -a             # Black, isort, Flake8, MyPy and file hygiene
```

The tests run the real pipeline on a synthetic dataset in the same star-schema format (`energy_forecast.synthetic`), so CI never needs the download. They include the classic ML-bug tests: future values that must not change past features, a shuffled split that would leak, and the loader picking only the target meter.

## Scope

In scope: facility-level forecasting, baseline comparison, monitoring and retraining. Out of scope (spec exclusions): machine-level predictions, equipment control, real-time PLC/SCADA integration, cost-savings estimates, and anomaly detection (planned as a later phase).

## Citation

Flynn et al., *Data* 2026, 11(5), 101. doi:10.3390/data11050101. Dataset: doi:10.5281/zenodo.19180972, licensed CC BY 4.0.

---

Kaoutar MEZOUAHI · ISMAGI, AI Engineering (CI2) · MLOps project
