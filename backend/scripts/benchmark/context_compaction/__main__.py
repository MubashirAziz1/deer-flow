"""CLI. ``run`` calls an external model; ``plan`` is offline. Neither runs under pytest."""

import argparse
import asyncio
import json
from pathlib import Path

from .compaction import ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("run", "Compact, answer and grade with an external model (needs COMPACTION_BENCH_* env vars)"), ("plan", "Offline: show which questions the configured keep/trigger would summarize")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
        command.add_argument("--transcript", type=Path, default=None, help="Hermes dict or messages_to_dict JSON (default: synthetic transcript from config)")
        command.add_argument("--questions", type=Path, default=None, help="JSON list of {id, q, gold, source_message_id} (default: planted facts)")
    run = commands.choices["run"]
    run.add_argument("--run-dir", type=Path, default=None, help="New folder for this run (default: next run_NN next to this package)")
    run.add_argument("--repetitions", type=int, default=1)
    run.add_argument("--arm", choices=ARMS, action="append", dest="arms", help="Repeat to select arms (default: config arms)")
    run.add_argument("--judge", action="store_true", help="Send non-exact answers to the LLM judge")
    args = parser.parse_args()
    if args.command == "plan":
        from .runner import plan

        print(json.dumps(asyncio.run(plan(args)), indent=2))
        return
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    from .runner import run_live

    results = asyncio.run(run_live(args))
    print(json.dumps({"run_dir": results["run_dir"], **results["report"]}, indent=2))


if __name__ == "__main__":
    main()
