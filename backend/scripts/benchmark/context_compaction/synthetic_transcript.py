"""Synthetic transcript generator for the compaction eval harness.

Generates a small deterministic transcript so CI smoke tests run without real
data. Real transcripts are supplied by path and never committed.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def synthetic_transcript(n_turns: int = 60, seed: int = 7) -> list[dict[str, Any]]:
    """Deterministic fake transcript with plantable facts for smoke tests.

    Every 10th turn plants a distinctive fact ("The deploy code for region
    N is XYZ") so smoke tests can assert recall mechanics without an LLM.
    """
    rng = random.Random(seed)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a test agent."},
        {"role": "user", "content": "Work through the checklist and remember the codes."},
    ]
    for i in range(n_turns):
        fact = ""
        if i % 10 == 0:
            fact = f" The deploy code for region {i // 10} is Z{rng.randint(1000, 9999)}."
        msgs.append(
            {
                "role": "assistant",
                "content": f"Working on step {i}.{fact}",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "function": {"name": "terminal", "arguments": json.dumps({"command": f"echo step {i}"})},
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"c{i}",
                "content": ("step output " * 200) + f"result-{i}",
            }
        )
    msgs.append({"role": "assistant", "content": "Checklist complete."})
    return msgs


def next_run_dir(base: Path) -> Path:
    """Create and return the next ``run_NN`` folder under ``base``."""
    used = [int(p.name[4:]) for p in base.glob("run_[0-9]*") if p.is_dir() and p.name[4:].isdigit()]
    run_dir = base / f"run_{max(used, default=0) + 1:02d}"
    run_dir.mkdir(parents=True)
    return run_dir


def main() -> None:
    r"""CLI: write a synthetic transcript into a new ``run_NN`` folder.

    Each invocation creates the next ``run_NN`` folder next to this file, so
    transcripts and later results of one run stay together.

    Quickstart (from ``backend/``):

        uv run python scripts/benchmark/context_compaction/synthetic_transcript.py --turns 200

    The benchmark's ``run`` command generates its own transcript; see README.md.
    """
    parser = argparse.ArgumentParser(description="Generate a synthetic transcript for the compaction eval.")
    parser.add_argument("--turns", type=int, default=60, help="number of assistant/tool turns (default: 60)")
    parser.add_argument("--seed", type=int, default=7, help="random seed (default: 7)")
    parser.add_argument("--run-dir", type=Path, default=None, help="existing or new folder to write into (default: next run_NN)")
    args = parser.parse_args()

    run_dir = args.run_dir or next_run_dir(Path(__file__).resolve().parent)
    run_dir.mkdir(parents=True, exist_ok=True)
    messages = synthetic_transcript(n_turns=args.turns, seed=args.seed)
    out = run_dir / "synthetic_transcript.json"
    out.write_text(json.dumps({"messages": messages}, indent=2), encoding="utf-8")
    print(f"Wrote {len(messages)} messages to {out}")


if __name__ == "__main__":
    main()
