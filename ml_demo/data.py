from contextlib import contextmanager
import fcntl
import json
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from sklearn.model_selection import train_test_split

from .common import FEATURES, RUNTIME, SEED, TARGET, USER_ID, write_json

DATA_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
DATA_DIR = RUNTIME / "data"
PARTITIONS = ("history", "fresh", "validation", "replay")
SCENARIOS = {"stable": 0, "drift": 5}


@contextmanager
def locked(name):
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME / f"{name}.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def source_data():
    archive_path = DATA_DIR / "uci-credit.zip"
    if not archive_path.exists():
        temporary = archive_path.with_suffix(".download")
        with urlopen(DATA_URL, timeout=60) as response:
            temporary.write_bytes(response.read())
        with ZipFile(temporary) as archive:
            invalid_member = archive.testzip()
            if invalid_member:
                raise ValueError(f"Corrupt workbook archive member: {invalid_member}")
        temporary.replace(archive_path)

    with ZipFile(archive_path) as archive:
        with archive.open("default of credit card clients.xls") as workbook:
            frame = pd.read_excel(workbook, header=1)
    frame = frame.rename(columns={"default payment next month": TARGET, "ID": USER_ID})
    frame = frame.loc[:, [USER_ID, *FEATURES, TARGET]].astype(int)
    if not frame[USER_ID].is_unique or set(frame[TARGET]) != {0, 1}:
        raise ValueError("Unexpected credit dataset schema")
    return frame


def split(frame, held_out_fraction):
    return train_test_split(
        frame, test_size=held_out_fraction, random_state=SEED, stratify=frame[TARGET]
    )


def prepare():
    manifest = DATA_DIR / "partitions.json"
    with locked("data"):
        if manifest.exists() and all((DATA_DIR / f"{part}.csv").exists() for part in PARTITIONS):
            return json.loads(manifest.read_text(encoding="utf-8"))

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        history, subsequent = split(source_data(), 0.50)
        fresh, holdout = split(subsequent, 0.50)
        validation, replay = split(holdout, 0.60)
        partitions = dict(zip(PARTITIONS, (history, fresh, validation, replay)))
        for name, frame in partitions.items():
            temporary = DATA_DIR / f"{name}.tmp"
            frame.to_csv(temporary, index=False)
            temporary.replace(DATA_DIR / f"{name}.csv")
        counts = {name: len(frame) for name, frame in partitions.items()}
        write_json(manifest, counts)
        return counts


def read_partition(name, scenario="stable"):
    frame = pd.read_csv(DATA_DIR / f"{name}.csv")
    if name != "history":
        frame["AGE"] += SCENARIOS[scenario]
    return frame
