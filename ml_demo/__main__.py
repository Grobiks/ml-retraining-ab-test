import argparse
import json

from .ab import promote, run_replay
from .audit import audit_db, initialize
from .data import prepare
from .modeling import bootstrap


def recent_logs(limit):
    initialize()
    with audit_db() as connection:
        rows = connection.execute(
            """
            SELECT requested_at, experiment_id, user_id, arm, model_version,
                   prediction, probability, percent_b
            FROM predictions ORDER BY id DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def main():
    parser = argparse.ArgumentParser(description="Credit-default retraining demo")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Download and partition the UCI dataset")
    commands.add_parser("bootstrap", help="Train the first Production model")
    replay = commands.add_parser("replay", help="Send held-out examples to the Flask router")
    replay.add_argument("--limit", type=positive_int, help="Limit requests for a quick demonstration")
    logs = commands.add_parser("logs", help="Show the most recent prediction audit entries")
    logs.add_argument("--limit", type=positive_int, default=8)
    promotion = commands.add_parser("promote", help="Apply a successful A/B decision")
    promotion.add_argument("experiment_id")
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare()
    elif args.command == "bootstrap":
        result = bootstrap()
    elif args.command == "replay":
        result = run_replay(args.limit)
    elif args.command == "logs":
        result = recent_logs(args.limit)
    else:
        result = promote(args.experiment_id)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
