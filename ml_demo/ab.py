import json
import os
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

import pandas as pd
from mlflow import MlflowClient
from scipy.stats import fisher_exact
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .audit import audit_db, initialize
from .common import FEATURES, MODEL_NAME, RUNTIME, TARGET, USER_ID, write_json
from .data import locked, read_partition
from .modeling import PRODUCTION, STAGING, stages

REPORT_DIR = RUNTIME / "reports"


def router_call(path, payload=None):
    url = f"{os.environ['ROUTER_URL']}/{path}"
    body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def score(frame):
    truth = frame[TARGET]
    prediction = frame["prediction"]
    return {
        "n": len(frame),
        "correct": int((truth == prediction).sum()),
        "accuracy": float(accuracy_score(truth, prediction)),
        "precision": float(precision_score(truth, prediction, zero_division=0)),
        "recall": float(recall_score(truth, prediction, zero_division=0)),
        "macro_f1": float(f1_score(truth, prediction, average="macro")),
        "roc_auc": float(roc_auc_score(truth, frame["probability"])),
        "confusion_matrix": confusion_matrix(truth, prediction, labels=[0, 1]).tolist(),
    }


def report(experiment_id, state, replay, scenario):
    with audit_db() as connection:
        logs = pd.read_sql_query(
            "SELECT user_id, arm, model_version, percent_b, prediction, probability "
            "FROM predictions WHERE experiment_id = ? ORDER BY id",
            connection, params=(experiment_id,),
        )
    labels = replay[[USER_ID, TARGET]].assign(user_id=lambda frame: frame[USER_ID].astype(str))
    merged = logs.merge(labels, on=USER_ID, validate="one_to_one")
    if len(merged) != len(replay) or len(logs) != len(replay):
        raise RuntimeError("The audit log and labeled replay batch do not match.")
    if set(merged["percent_b"]) != {state["percent_b"]}:
        raise RuntimeError("Traffic settings changed during replay. Start a new experiment.")

    groups = {arm: merged.loc[merged["arm"] == arm] for arm in ("A", "B")}
    versions = {"A": state["production_version"], "B": state["staging_version"]}
    if any(frame.empty or set(frame["model_version"]) != {versions[arm]}
           for arm, frame in groups.items()):
        raise RuntimeError("Missing or mixed model versions in the audit log. Start a new experiment.")
    if any(frame[TARGET].nunique() != 2 for frame in groups.values()):
        raise RuntimeError("Both label classes must be represented in each arm.")

    results = {arm: {"version": versions[arm], **score(frame)} for arm, frame in groups.items()}
    a, b = results["A"], results["B"]
    table = [[stats["correct"], stats["n"] - stats["correct"]] for stats in (a, b)]
    p_value = float(fisher_exact(table, alternative="two-sided").pvalue)
    min_arm = int(os.environ["AB_MIN_PER_ARM"])
    alpha = float(os.environ["AB_ALPHA"])
    max_recall_drop = float(os.environ["AB_MAX_RECALL_DROP"])

    checks = {
        "minimum_sample_in_both_groups": min(a["n"], b["n"]) >= min_arm,
        "accuracy_improved": b["accuracy"] > a["accuracy"],
        "accuracy_difference_significant": p_value < alpha,
        "default_recall_within_tolerance": b["recall"] >= a["recall"] - max_recall_drop,
    }
    return {
        "experiment_id": experiment_id,
        "experiment_type": "offline_replay",
        "scenario": scenario,
        "configured_percent_b": state["percent_b"],
        "observed_percent_b": round(100 * b["n"] / len(replay), 2),
        "groups": results,
        "accuracy_difference_b_minus_a": b["accuracy"] - a["accuracy"],
        "recall_difference_b_minus_a": b["recall"] - a["recall"],
        "accuracy_fisher_two_sided_p_value": p_value,
        "thresholds": {"alpha": alpha, "min_per_arm": min_arm, "max_recall_drop": max_recall_drop},
        "checks": checks,
        "decision": "promote_b" if all(checks.values()) else "keep_a",
    }


def markdown(summary):
    a, b = (summary["groups"][arm] for arm in ("A", "B"))
    checks = summary["checks"]
    thresholds = summary["thresholds"]
    decision = "Перевести B в Production." if summary["decision"] == "promote_b" else "Оставить A в Production."
    lines = [
        "# Результаты A/B-теста",
        "",
        f"Прогон `{summary['experiment_id']}`, сценарий `{summary['scenario']}`. "
        "Офлайн-симуляция на отложенных размеченных данных.",
        f"Доля B по настройке — {summary['configured_percent_b']}%. "
        f"Доля B в прогоне — {summary['observed_percent_b']}%.",
        "",
        f"| Метрика | A, версия {a['version']} | B, версия {b['version']} |",
        "| --- | ---: | ---: |",
        f"| Наблюдений | {a['n']} | {b['n']} |",
    ]
    for key, label in [
        ("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall дефолтов"),
        ("macro_f1", "Macro F1"), ("roc_auc", "ROC-AUC"),
    ]:
        lines.append(f"| {label} | {a[key]:.4f} | {b[key]:.4f} |")
    lines += [
        "",
        f"Точный тест Фишера для правильных и ошибочных прогнозов, p = "
        f"{summary['accuracy_fisher_two_sided_p_value']:.6g}.",
        "",
        f"Пороги решения — α = {thresholds['alpha']:g}, минимум "
        f"{thresholds['min_per_arm']} наблюдений на группу, допустимое снижение Recall "
        f"{100 * thresholds['max_recall_drop']:g} п. п.",
        "",
        f"- Минимум наблюдений в каждой группе — {'да' if checks['minimum_sample_in_both_groups'] else 'нет'}.",
        f"- Accuracy у B выше — {'да' if checks['accuracy_improved'] else 'нет'}.",
        f"- Разница Accuracy значима — {'да' if checks['accuracy_difference_significant'] else 'нет'}.",
        f"- Recall дефолтов в допустимых границах — {'да' if checks['default_recall_within_tolerance'] else 'нет'}.",
        "",
        f"**Решение.** {decision}",
        "",
        "Тест измеряет качество классификации. Данных о бизнес-эффекте и реальном трафике в этом прогоне нет.",
        "",
    ]
    return "\n".join(lines)


def run_replay(limit=None):
    initialize()
    state = router_call("traffic")
    if not state["production_version"] or not state["staging_version"] or not 0 < state["percent_b"] < 100:
        raise RuntimeError("Set traffic between 1 and 99 percent with both models available.")

    client = MlflowClient()
    candidate = client.get_model_version(MODEL_NAME, state["staging_version"])
    scenario = client.get_run(candidate.run_id).data.params["scenario"]
    replay = read_partition("replay", scenario).sample(frac=1, random_state=42)
    if limit is not None:
        replay = replay.head(limit)
    experiment_id = str(uuid4())
    print(f"Experiment {experiment_id}; sending {len(replay)} requests.")

    rows = replay[[USER_ID, *FEATURES]].to_dict(orient="records")
    for number, row in enumerate(rows, start=1):
        user_id = row.pop(USER_ID)
        router_call("predict", {"experiment_id": experiment_id, "user_id": user_id, "features": row})
        if number % 250 == 0:
            print(f"{number}/{len(replay)} requests sent")

    summary = report(experiment_id, state, replay, scenario)
    write_json(REPORT_DIR / f"{experiment_id}.json", summary)
    (REPORT_DIR / f"{experiment_id}.md").write_text(markdown(summary), encoding="utf-8")
    return summary


def promote(experiment_id):
    experiment_id = str(UUID(experiment_id))
    summary = json.loads((REPORT_DIR / f"{experiment_id}.json").read_text(encoding="utf-8"))
    if summary["decision"] != "promote_b" or not all(summary["checks"].values()):
        raise ValueError("The A/B report does not authorize promotion.")

    production = summary["groups"]["A"]["version"]
    candidate = summary["groups"]["B"]["version"]
    with locked("registry"):
        active = stages()
        if active.get(PRODUCTION) == candidate:
            return {"status": "already_in_production", "version": candidate}
        if (active.get(PRODUCTION), active.get(STAGING)) != (production, candidate):
            raise RuntimeError("Registry versions changed since the experiment.")
        client = MlflowClient()
        client.transition_model_version_stage(
            MODEL_NAME, candidate, PRODUCTION, archive_existing_versions=True
        )
        return {"status": "production", "version": candidate, "previous_version": production}
