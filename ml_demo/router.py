from functools import lru_cache
from hashlib import sha256
import json
import math
import os

from flask import Flask, request
import pandas as pd

from .audit import audit_db, initialize
from .common import FEATURES
from .modeling import PRODUCTION, STAGING, load_model, stages

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16_384
initialize()


def traffic_percent():
    with audit_db() as connection:
        row = connection.execute(
            "SELECT value FROM settings WHERE name = 'percent_b'"
        ).fetchone()
    return row["value"] if row else int(os.environ["AB_PERCENT_B"])


def traffic_state():
    active = stages()
    return {
        "percent_b": traffic_percent(),
        "production_version": active.get(PRODUCTION),
        "staging_version": active.get(STAGING),
    }


@lru_cache(maxsize=4)
def model(version):
    return load_model(version)


@app.get("/traffic")
def get_traffic():
    return traffic_state()


@app.put("/traffic")
def set_traffic():
    payload = request.get_json()
    percent = payload.get("percent_b") if isinstance(payload, dict) else None
    if type(percent) is not int or not 0 <= percent <= 100:
        return {"error": "percent_b must be an integer from 0 to 100"}, 400
    if percent and STAGING not in stages():
        return {"error": "No Staging model is available for group B"}, 409

    with audit_db() as connection:
        connection.execute(
            "INSERT OR REPLACE INTO settings (name, value) VALUES ('percent_b', ?)", (percent,)
        )
    return traffic_state()


@app.post("/predict")
def predict():
    payload = request.get_json()
    if not isinstance(payload, dict):
        return {"error": "Expected a JSON object"}, 400
    user_id = payload.get("user_id")
    features = payload.get("features")
    experiment_id = payload.get("experiment_id")
    if type(user_id) not in (str, int) or not str(user_id).strip() or len(str(user_id)) > 100:
        return {"error": "user_id must be a non-empty string or integer"}, 400
    if experiment_id is not None and (
        not isinstance(experiment_id, str) or not 1 <= len(experiment_id) <= 64
    ):
        return {"error": "experiment_id must be a non-empty string of at most 64 characters"}, 400
    if not isinstance(features, dict) or set(features) != set(FEATURES):
        return {"error": "Expected exactly the model input features", "features": list(FEATURES)}, 400
    if any(type(value) not in (int, float) or not -1e12 <= value <= 1e12
           or not math.isfinite(value) for value in features.values()):
        return {"error": "Feature values must be finite numbers in [-1e12, 1e12]"}, 400

    state = traffic_state()
    production = state["production_version"]
    staging = state["staging_version"]
    if not production:
        return {"error": "Production model unavailable; bootstrap it first"}, 503

    bucket = int.from_bytes(sha256(str(user_id).encode()).digest()[:8], "big") % 10_000
    use_b = staging is not None and bucket < state["percent_b"] * 100
    arm, version = ("B", staging) if use_b else ("A", production)
    frame = pd.DataFrame([features], columns=FEATURES)
    pipeline = model(version)
    prediction = int(pipeline.predict(frame)[0])
    probability = float(pipeline.predict_proba(frame)[0, 1])

    with audit_db() as connection:
        connection.execute(
            """
            INSERT INTO predictions
                (experiment_id, user_id, arm, model_version, percent_b, features, prediction, probability)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (experiment_id, str(user_id), arm, version, state["percent_b"],
             json.dumps(features, allow_nan=False), prediction, probability),
        )
    return {
        "user_id": str(user_id),
        "arm": arm,
        "model_version": version,
        "prediction": prediction,
        "probability_default": probability,
    }
