"""Airflow DAG integrity. Skipped where Airflow is not installed (it does not run
natively on Windows); the CI ``airflow`` job installs it and runs this file."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("airflow")

DAGS = Path(__file__).resolve().parents[1] / "airflow" / "dags"


@pytest.fixture(scope="module")
def dagbag():
    from airflow.models import DagBag

    return DagBag(dag_folder=str(DAGS), include_examples=False)


def test_dags_import_without_errors(dagbag):
    assert dagbag.import_errors == {}
    assert {"energy_forecast_training", "energy_forecast_monitoring"} <= set(dagbag.dag_ids)


def test_training_dag_order(dagbag):
    dag = dagbag.get_dag("energy_forecast_training")
    chain = ["ingest", "validate_raw", "clean", "build_features", "train", "monitor"]
    for up, down in zip(chain[:-1], chain[1:]):
        assert down in dag.get_task(up).downstream_task_ids


def test_monitoring_dag_branches_to_retraining(dagbag):
    dag = dagbag.get_dag("energy_forecast_monitoring")
    assert dag.get_task("decide").downstream_task_ids == {"trigger_retraining", "model_healthy"}
    assert dag.get_task("trigger_retraining").trigger_dag_id == "energy_forecast_training"


def test_tasks_push_one_xcom_each(dagbag):
    """Dict keys that look like paths ("dim/x.parquet") must never become XCom keys."""
    for dag_id in ("energy_forecast_training", "energy_forecast_monitoring"):
        for task in dagbag.get_dag(dag_id).tasks:
            assert getattr(task, "multiple_outputs", False) is False, (dag_id, task.task_id)
