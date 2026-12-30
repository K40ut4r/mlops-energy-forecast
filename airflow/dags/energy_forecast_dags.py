"""Airflow orchestration of the Smart Energy Forecast pipeline.

Two DAGs:

* ``energy_forecast_training`` (weekly, or triggered): ingest -> validate ->
  clean -> features -> train (compare, register, promote, export) -> monitor.
* ``energy_forecast_monitoring`` (daily): drift + performance check, then a
  branch: if ``retrain_decision.json`` asks for retraining, trigger the
  training DAG (the feedback loop); otherwise stop.

Each task calls the same stage function as ``dvc repro`` and the CLI
(:mod:`energy_forecast.pipeline`), so the three entry points stay identical.
Inside the container the project is mounted at ``/opt/project`` and
``ENERGY_PARAMS`` points at its ``params.yaml``.
"""

from __future__ import annotations

from datetime import datetime, timedelta

try:  # Airflow 3
    from airflow.providers.standard.operators.empty import EmptyOperator
    from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
    from airflow.sdk import dag, task
except ImportError:  # Airflow 2.x
    from airflow.decorators import dag, task  # type: ignore[no-redef]
    from airflow.operators.empty import EmptyOperator  # type: ignore[no-redef]
    from airflow.operators.trigger_dagrun import TriggerDagRunOperator  # type: ignore[no-redef]

DEFAULT_ARGS = {
    "owner": "energy-mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}
TRAINING_DAG = "energy_forecast_training"
# Every task returns one summary dict, stored as a single XCom. With a ``-> dict``
# annotation TaskFlow would otherwise push each key as its own XCom, and keys such
# as "dim/dim_asset.parquet" break the Airflow 3 execution API (HTTP 404).


def _params():
    from energy_forecast.config import load_params

    return load_params()


@dag(
    dag_id=TRAINING_DAG,
    description="Ingest, validate, clean, build features, train, register and monitor",
    schedule="@weekly",
    start_date=datetime(2025, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["energy", "training"],
)
def energy_forecast_training():
    """Full retraining pipeline."""

    @task(multiple_outputs=False)
    def ingest() -> dict:
        from energy_forecast.pipeline import stage_ingest

        return stage_ingest(_params())

    @task(multiple_outputs=False)
    def validate_raw() -> dict:
        from energy_forecast.pipeline import stage_validate_raw

        summary = stage_validate_raw(_params())
        return {"success": summary["success"], "rows": summary["rows"]}

    @task(multiple_outputs=False)
    def clean() -> dict:
        from energy_forecast.pipeline import stage_clean

        report = stage_clean(_params())
        return {"usable_pct": report["usable_pct"], "windows": report["windows"]}

    @task(multiple_outputs=False)
    def build_features() -> dict:
        from energy_forecast.pipeline import stage_features

        return stage_features(_params())

    @task(execution_timeout=timedelta(hours=1), multiple_outputs=False)
    def train() -> dict:
        from energy_forecast.pipeline import stage_train

        out = stage_train(_params())
        return {h: v["decision"] for h, v in out.items()}

    @task(multiple_outputs=False)
    def monitor() -> dict:
        from energy_forecast.pipeline import stage_monitor

        return stage_monitor(_params())

    ingest() >> validate_raw() >> clean() >> build_features() >> train() >> monitor()


@dag(
    dag_id="energy_forecast_monitoring",
    description="Daily drift and accuracy check; triggers retraining when needed",
    schedule="@daily",
    start_date=datetime(2025, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["energy", "monitoring"],
)
def energy_forecast_monitoring():
    """Monitoring with a retraining branch (feedback loop)."""

    @task(multiple_outputs=False)
    def check_drift_and_accuracy() -> dict:
        from energy_forecast.pipeline import stage_monitor

        return stage_monitor(_params())

    @task.branch(multiple_outputs=False)
    def decide(decision: dict) -> str:
        return "trigger_retraining" if decision.get("retrain") else "model_healthy"

    trigger = TriggerDagRunOperator(task_id="trigger_retraining", trigger_dag_id=TRAINING_DAG)
    healthy = EmptyOperator(task_id="model_healthy")
    decide(check_drift_and_accuracy()) >> [trigger, healthy]


energy_forecast_training()
energy_forecast_monitoring()
