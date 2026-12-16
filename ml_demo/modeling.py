import json
import os
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from .common import FEATURES, MODEL_NAME, RUNTIME, SEED, TARGET, write_json
from .data import locked, prepare, read_partition

TRAINING_DIR = RUNTIME / "training"
STAGING = "Staging"
PRODUCTION = "Production"


def stages():
    client = MlflowClient()
    if not client.search_registered_models(filter_string=f"name = '{MODEL_NAME}'"):
        return {}
    return {
        version.current_stage: version.version
        for version in client.get_latest_versions(MODEL_NAME, stages=[PRODUCTION, STAGING])
    }


def load_model(version):
    return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")


def check_drift(scenario):
    prepare()
    reference = read_partition("history")["AGE"]
    current = read_partition("fresh", scenario)["AGE"]
    result = ks_2samp(reference, current, method="asymp")
    threshold = float(os.environ["DRIFT_KS_THRESHOLD"])
    return {
        "scenario": scenario,
        "feature": "AGE",
        "reference_mean": float(reference.mean()),
        "current_mean": float(current.mean()),
        "ks_statistic": float(result.statistic),
        "ks_p_value": float(result.pvalue),
        "threshold": threshold,
        "retrain": bool(result.statistic > threshold),
    }


def register(run_id):
    client = MlflowClient()
    existing = [
        version for version in client.search_model_versions(f"run_id = '{run_id}'")
        if version.name == MODEL_NAME
    ]
    if existing:
        return existing[0].version
    return mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME).version


@contextmanager
def pycaret_mlflow_logging():
    from pycaret.loggers import mlflow_logger

    # PyCaret 3.3.2 expects a list. MLflow 2.18 exposes it through thread-local storage.
    stack = mlflow_logger._active_run_stack.get()
    initial_depth = len(stack)
    with patch.object(mlflow_logger, "_active_run_stack", stack):
        status = "FAILED"
        try:
            yield
            status = "FINISHED"
        finally:
            while len(stack) > initial_depth:
                mlflow.end_run(status=status)


def train(job_id, scenario, *, baseline=False):
    from pycaret.classification import ClassificationExperiment

    prepare()
    directory = TRAINING_DIR / sha256(job_id.encode()).hexdigest()[:20]
    manifest = directory / "training.json"
    with locked(f"train-{directory.name}"):
        if manifest.exists():
            return json.loads(manifest.read_text(encoding="utf-8"))

        directory.mkdir(parents=True, exist_ok=True)
        dataset = read_partition("history" if baseline else "fresh", scenario)
        validation = read_partition("validation", scenario)
        name = f"credit-default-{'baseline' if baseline else directory.name}"

        comparison = directory / "cv_results.csv"
        model_path = directory / "best_model"
        with pycaret_mlflow_logging():
            experiment = ClassificationExperiment()
            experiment.setup(
                data=dataset[[*FEATURES, TARGET]],
                target=TARGET,
                session_id=SEED,
                fold=3,
                n_jobs=1,
                normalize=True,
                log_experiment=True,
                experiment_name=name,
                log_plots=False,
                html=False,
                verbose=False,
                system_log=False,
                memory=False,
            )
            if baseline:
                winner = experiment.create_model("lr", verbose=False)
            else:
                winner = experiment.compare_models(
                    include=["lr", "rf", "lightgbm"], sort="AUC", errors="raise", verbose=False
                )
            experiment.pull().to_csv(comparison, index=baseline)

            pipeline = experiment.finalize_model(winner)
            experiment.save_model(pipeline, str(model_path), verbose=False)
        predictions = pipeline.predict_proba(validation[list(FEATURES)])[:, 1]
        auc = float(roc_auc_score(validation[TARGET], predictions))

        mlflow.set_experiment(name)
        with mlflow.start_run(run_name="selected-pipeline") as run:
            mlflow.log_params({
                "job_id": job_id,
                "scenario": scenario,
                "estimator": type(winner).__name__,
                "training_rows": len(dataset),
                "validation_rows": len(validation),
            })
            mlflow.log_metric("validation_roc_auc", auc)
            mlflow.log_artifact(str(comparison))
            mlflow.sklearn.log_model(
                pipeline, "model", pip_requirements=str(Path(__file__).parents[1] / "requirements.txt")
            )
            result = {
                "run_id": run.info.run_id,
                "scenario": scenario,
                "estimator": type(winner).__name__,
                "validation_auc": auc,
            }
        write_json(manifest, result)
        return result


def bootstrap():
    with locked("registry"):
        production = stages().get(PRODUCTION)
        if production:
            return {"status": "already_in_production", "version": production}

        result = train("baseline", "stable", baseline=True)
        version = register(result["run_id"])
        MlflowClient().transition_model_version_stage(MODEL_NAME, version, PRODUCTION)
        return {**result, "status": "production", "version": version}


def stage_candidate(result):
    with locked("registry"):
        active = stages()
        production_version = active.get(PRODUCTION)
        if not production_version:
            raise RuntimeError("Run 'python -m ml_demo bootstrap' before retraining.")

        validation = read_partition("validation", result["scenario"])
        production = load_model(production_version)
        production_score = production.predict_proba(validation[list(FEATURES)])[:, 1]
        production_auc = float(roc_auc_score(validation[TARGET], production_score))
        minimum = float(os.environ["MIN_STAGING_AUC"])
        max_drop = float(os.environ["MAX_STAGING_AUC_DROP"])
        candidate_auc = result["validation_auc"]
        report = {
            **result,
            "production_version": production_version,
            "production_auc": production_auc,
            "min_candidate_auc": minimum,
            "max_auc_drop": max_drop,
        }
        client = MlflowClient()
        client.log_metric(result["run_id"], "production_validation_roc_auc", production_auc)
        if candidate_auc < max(minimum, production_auc - max_drop):
            return {**report, "status": "rejected_by_quality_gate"}

        existing_production = client.get_model_version(MODEL_NAME, production_version)
        if existing_production.run_id == result["run_id"]:
            return {**report, "status": "already_in_production", "version": production_version}
        version = register(result["run_id"])
        if active.get(STAGING) != version:
            client.transition_model_version_stage(
                MODEL_NAME, version, STAGING, archive_existing_versions=True
            )
        return {**report, "status": "staging", "version": version}
