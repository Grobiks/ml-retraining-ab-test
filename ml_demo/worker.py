from flask import Flask, request

from .modeling import check_drift, stage_candidate, train

app = Flask(__name__)


@app.post("/drift")
def drift():
    return check_drift(request.get_json()["scenario"])


@app.post("/train")
def retrain():
    payload = request.get_json()
    return train(payload["job_id"], payload["scenario"])


@app.post("/register")
def register():
    return stage_candidate(request.get_json())
