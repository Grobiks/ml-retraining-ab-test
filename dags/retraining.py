import json
import logging
import os
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from airflow.decorators import dag, task
from airflow.models.param import Param
from airflow.operators.python import get_current_context


def call_worker(route, payload):
    url = f"{os.environ['WORKER_URL']}/{route}"
    request = Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urlopen(request, timeout=1220) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"Worker /{route} returned HTTP {error.code}; check worker logs.") from error
    logging.info("%s: %s", route, json.dumps(result, indent=2))
    return result


@dag(
    dag_id="credit_model_retraining",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={
        "scenario": Param(
            "stable",
            enum=["stable", "drift"],
            description="stable: original age; drift: add five years to new observations.",
        ),
    },
    tags=["ml", "retraining"],
)
def credit_model_retraining():
    @task
    def monitor_drift():
        scenario = get_current_context()["params"]["scenario"]
        return call_worker("drift", {"scenario": scenario})

    @task.short_circuit
    def needs_retraining(drift):
        return drift["retrain"]

    @task
    def train_candidate(drift):
        return call_worker("train", {
            "job_id": get_current_context()["run_id"],
            "scenario": drift["scenario"],
        })

    @task
    def register_candidate(candidate):
        return call_worker("register", candidate)

    drift = monitor_drift()
    candidate = train_candidate(drift)
    needs_retraining(drift) >> candidate
    register_candidate(candidate)


credit_model_retraining()
