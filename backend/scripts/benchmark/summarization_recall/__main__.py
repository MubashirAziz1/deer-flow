"""CLI: ``python -m scripts.benchmark.summarization_recall {plan,run,report}`` from ``backend/``."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from scripts.benchmark.summarization_recall.policies import POLICIES
from scripts.benchmark.summarization_recall.report import render
from scripts.benchmark.summarization_recall.runner import RunSettings, plan, run
from scripts.benchmark.summarization_recall.transcript import write_synthetic

DEFAULT_ARMS = "default+recovery,trim16k+recovery"


def make_ask(model_name: str | None, app_config):
    """An answer/judge/question model from config.yaml; credentials resolve through it."""
    from langchain_core.messages import HumanMessage

    from deerflow.models.factory import create_chat_model
    from deerflow.utils.messages import message_content_to_text

    model = create_chat_model(name=model_name, thinking_enabled=False, app_config=app_config, attach_tracing=False)

    async def ask(prompt: str) -> str:
        response = await model.ainvoke([HumanMessage(content=prompt)])
        return message_content_to_text(response.content)

    return ask


def _settings(args: argparse.Namespace) -> RunSettings:
    return RunSettings(
        out_dir=Path(args.out) if getattr(args, "out", None) else Path("."),
        arms=[a.strip() for a in args.arms.split(",") if a.strip()],
        transcript=Path(args.transcript) if args.transcript else None,
        cap_tokens=args.cap_tokens or None,
        synthetic_turns=args.synthetic_turns,
        synthetic_seed=args.synthetic_seed,
        questions=getattr(args, "questions", 15),
        question_policy=getattr(args, "question_policy", "default"),
        also_uncompacted=getattr(args, "also_uncompacted", False),
        repetitions=getattr(args, "repetitions", 1),
        concurrency=getattr(args, "concurrency", 4),
        run_model=args.run_model,
        summary_model=args.summary_model,
        eval_model=getattr(args, "eval_model", None),
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="summarization_recall", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def synthetic_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--synthetic-turns", type=int, default=200, help="synthetic fixture length; every 10th turn plants a deploy code")
        p.add_argument("--synthetic-seed", type=int, default=7, help="seed for the planted deploy codes")

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--transcript", help="Hermes-shaped JSON ({'messages': [...]}); omit to start with the synthetic fixture")
        p.add_argument("--cap-tokens", type=int, default=500_000, help="keep the chronological prefix up to this many chars/4 tokens; 0 = no cap")
        synthetic_options(p)
        p.add_argument("--arms", default=DEFAULT_ARMS, help=f"comma-separated <policy>[+recovery]; policies: {', '.join(POLICIES)}")
        p.add_argument("--run-model", help="config.yaml model name the run executes with (sizes the window; default models[0])")
        p.add_argument("--summary-model", help="config.yaml model name that writes summaries (default: the run model)")

    p_synthetic = sub.add_parser("synthetic", help="write the synthetic fixture and its planted questions; no config or model needed")
    synthetic_options(p_synthetic)
    p_synthetic.add_argument("--out", required=True, help="JSON file to write ({'messages': [...]}); questions go next to it")

    p_plan = sub.add_parser("plan", help="partition every arm without calling a model")
    common(p_plan)

    p_run = sub.add_parser("run", help="compact, answer and judge")
    common(p_run)
    p_run.add_argument("--out", required=True, help="run directory (keep it under runs/, which is gitignored)")
    p_run.add_argument("--questions", type=int, default=15)
    p_run.add_argument("--question-policy", default="default", choices=list(POLICIES))
    p_run.add_argument("--also-uncompacted", action="store_true", help="add the full-transcript control arm (recall ceiling)")
    p_run.add_argument("--repetitions", type=int, default=1)
    p_run.add_argument("--concurrency", type=int, default=4)
    p_run.add_argument("--eval-model", help="config.yaml model for questions, answers and judging (default: models[0])")

    p_report = sub.add_parser("report", help="print the scorecard and write scorecard.md")
    p_report.add_argument("out")

    args = parser.parse_args()
    if args.command == "report":
        print(render(Path(args.out)))
        return
    if args.command == "synthetic":
        print(json.dumps(write_synthetic(Path(args.out), turns=args.synthetic_turns, seed=args.synthetic_seed), indent=1))
        return

    from deerflow.config.app_config import get_app_config

    app_config = get_app_config()
    settings = _settings(args)
    if args.command == "plan":
        print(json.dumps(plan(app_config, settings), indent=1))
        return

    ask = make_ask(settings.eval_model, app_config)
    asyncio.run(run(app_config, settings, ask=ask, now=lambda: datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")))
    print(render(settings.out_dir))


if __name__ == "__main__":
    main()
