from contextlib import contextmanager
import sqlite3

from .common import RUNTIME


@contextmanager
def audit_db():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(RUNTIME / "requests.sqlite", timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize():
    with audit_db() as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS settings (
                name TEXT PRIMARY KEY,
                value INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY,
                requested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                experiment_id TEXT,
                user_id TEXT NOT NULL,
                arm TEXT NOT NULL,
                model_version TEXT NOT NULL,
                percent_b INTEGER NOT NULL,
                features TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                probability REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS predictions_experiment
                ON predictions (experiment_id);
        """)
