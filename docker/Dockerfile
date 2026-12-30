# One image for the API, the dashboard and the MLflow server.
# The project (params.yaml, data/, models/, reports/) is mounted at /app/project,
# so the image holds code only and models come from DVC (hybrid inference).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    ENERGY_PARAMS=/app/project/params.yaml \
    MODEL_SOURCE=auto

# libgomp: OpenMP runtime for XGBoost and scikit-learn; curl: health checks
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY constraints ./constraints
COPY src ./src
RUN pip install -c constraints/model-runtime.txt ".[ml,api,dashboard]"
COPY dashboard ./dashboard

RUN useradd --create-home --uid 1000 app && mkdir -p /app/project && chown -R app /app
USER app

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "energy_forecast.api.main:app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
