"""Benchmark orchestration. Imports the runtime but does no I/O on import.

``run_benchmark`` is model-agnostic: it receives the model entries for the
in-memory AppConfig, so the offline test and ``plan`` use the stub classes in
``stubs.py`` and ``run`` uses an OpenAI-compatible endpoint from environment
variables. Every model is built by the production ``create_chat_model``.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AnyMessage, HumanMessage

from .compaction import ANSWER_MODEL, ARMS, COMPACTED_ARMS, JUDGE_MODEL, SUMMARY_MODEL, build_app_config, build_contexts, build_middleware, classify, compact, compaction_stats, metered, position_bucket
from .grading import deterministic_grade, parse_judge
from .prompts import ANSWER_PROMPT, JUDGE_PROMPT, PROMPTS
from .questions import load_questions, planted_fact_questions
from .report import public_row, summarize
from .synthetic_transcript import next_run_dir, synthetic_transcript
from .to_langchain_messages import LANGCHAIN_FILE, dump_langchain_messages, load_transcript_messages, to_langchain_messages

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
DEFAULT_CONFIG = ROOT / "config.json"
STUBS = "scripts.benchmark.context_compaction.stubs"
ENV = {
    "base_url": "COMPACTION_BENCH_BASE_URL",
    "api_key": "COMPACTION_BENCH_API_KEY",
    "summary_model": "COMPACTION_BENCH_SUMMARY_MODEL",
    "answer_model": "COMPACTION_BENCH_ANSWER_MODEL",
    "judge_model": "COMPACTION_BENCH_JUDGE_MODEL",
}
PRODUCTION_SOURCES = (
    "backend/packages/harness/deerflow/agents/middlewares/summarization_middleware.py",
    "backend/packages/harness/deerflow/agents/middlewares/durable_context_middleware.py",
    "backend/packages/harness/deerflow/config/summarization_config.py",
)
_CONFIG_FIELDS = {"protocol", "synthetic", "summarization", "arms", "temperature", "max_tokens", "context_window", "http_timeout_seconds", "max_retries", "seed", "concurrency"}

ModelEntries = Callable[[int], list[dict]]


# ---------------------------------------------------------------- config


def load_config(path: Path) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != _CONFIG_FIELDS:
        raise ValueError(f"Config fields must be exactly {sorted(_CONFIG_FIELDS)}; provider settings belong in environment variables")
    summarization = config["summarization"]
    if set(summarization) != {"trigger", "keep", "trim_tokens_to_summarize"}:
        raise ValueError("summarization needs trigger, keep and trim_tokens_to_summarize")
    if not set(config["arms"]) <= set(ARMS) or not config["arms"]:
        raise ValueError(f"arms must be a non-empty subset of {ARMS}")
    if set(config["max_tokens"]) != {"summary", "answer", "judge"}:
        raise ValueError("max_tokens needs summary, answer and judge")
    for name in ("context_window", "http_timeout_seconds", "concurrency"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")
    if not isinstance(config["temperature"], (int, float)) or not math.isfinite(config["temperature"]) or not 0 <= config["temperature"] <= 2:
        raise ValueError("temperature must be finite and between 0 and 2")
    if config["max_retries"] != 0:
        raise ValueError("This protocol does not retry provider calls")
    return config


def stub_model_entries(*, keep_regions: str = "all", judge_score: int = 0, blank_summary: bool = False) -> ModelEntries:
    def entries(repetition: int) -> list[dict]:
        return [
            {"name": SUMMARY_MODEL, "use": f"{STUBS}:StubSummaryModel", "model": "stub-summary", "keep_regions": keep_regions, "blank": blank_summary},
            {"name": ANSWER_MODEL, "use": f"{STUBS}:StubAnswerModel", "model": "stub-answer"},
            {"name": JUDGE_MODEL, "use": f"{STUBS}:StubAnswerModel", "model": "stub-judge", "judge_score": judge_score},
        ]

    return entries


def live_settings() -> dict:
    values = {key: os.environ.get(name, "").strip() for key, name in ENV.items()}
    if not values["base_url"] or not values["summary_model"]:
        raise ValueError(f"Set {ENV['base_url']} and {ENV['summary_model']}; {ENV['api_key']} is optional for keyless endpoints")
    values["answer_model"] = values["answer_model"] or values["summary_model"]
    values["judge_model"] = values["judge_model"] or values["answer_model"]
    return values


def live_model_entries(config: dict, settings: dict) -> ModelEntries:
    """OpenAI-compatible entries. The key lives only in this in-memory config."""

    def entries(repetition: int) -> list[dict]:
        common = {
            "use": "langchain_openai:ChatOpenAI",
            "base_url": settings["base_url"],
            "api_key": settings["api_key"] or "unused",
            "temperature": config["temperature"],
            "max_retries": config["max_retries"],
            "timeout": config["http_timeout_seconds"],
            "context_window": config["context_window"],
            "seed": config["seed"] + repetition,
        }
        return [
            {**common, "name": SUMMARY_MODEL, "model": settings["summary_model"], "max_tokens": config["max_tokens"]["summary"]},
            {**common, "name": ANSWER_MODEL, "model": settings["answer_model"], "max_tokens": config["max_tokens"]["answer"]},
            {**common, "name": JUDGE_MODEL, "model": settings["judge_model"], "max_tokens": config["max_tokens"]["judge"]},
        ]

    return entries


# ---------------------------------------------------------------- answering


async def _ask(model, prompt: str) -> tuple[str | None, str | None]:
    try:
        response = await model.ainvoke([HumanMessage(content=prompt)])
        return response.text, None
    except Exception as exc:  # provider errors may carry endpoint values; keep the type only
        return None, type(exc).__name__


async def _answer_one(answer_model, judge_model, semaphore: asyncio.Semaphore, context: str, qa: dict) -> dict:
    async with semaphore:
        answer, error_type = await _ask(answer_model, ANSWER_PROMPT.format(context=context, question=qa["q"]))
        grade = deterministic_grade(answer, qa["gold"])
        judge_score, judge_why = None, None
        if judge_model is not None and error_type is None and grade["score"] < 2:
            raw, judge_error = await _ask(judge_model, JUDGE_PROMPT.format(question=qa["q"], gold=qa["gold"], answer=answer))
            if judge_error is None:
                verdict = parse_judge(raw)
                judge_score, judge_why = verdict["score"], verdict["why"]
            else:
                error_type = f"judge:{judge_error}"
    return {
        "answer": answer,
        "deterministic_score": grade["score"],
        "deterministic_match": grade["match"],
        "judge_score": judge_score,
        "judge_why": judge_why,
        "score": judge_score if judge_score is not None else grade["score"],
        "error_type": error_type,
    }


async def run_benchmark(*, messages: list[AnyMessage], questions: list[dict], config: dict, model_entries: ModelEntries, arms: list[str], repetitions: int = 1, judge: bool = False) -> dict:
    """Compact, answer and grade. Returns private rows, compaction stats and summaries."""
    from deerflow.models import create_chat_model

    position = {message.id: index for index, message in enumerate(messages)}
    rows, compactions, summaries, policy = [], [], [], None
    for repetition in range(repetitions):
        app_config = build_app_config(config, model_entries(repetition))
        middleware = build_middleware(app_config, config)
        policy = policy or middleware.release_policy_parameters()
        # A chunk-cap breach starts a cooldown keyed by thread; separate threads
        # keep one repetition's breach from blocking the next.
        compaction = await compact(middleware, messages, thread_id="bench" if repetition == 0 else f"bench-r{repetition}")
        stats = compaction_stats(middleware, messages, compaction)
        result = compaction["result"]
        classes = classify(messages, result) if result is not None else {}
        stats["question_classes"] = dict(Counter(classes.get(qa["source_message_id"], "not_compacted") for qa in questions))
        contexts = build_contexts(messages, compaction, arms)
        stats["context_chars"] = {arm: len(text) for arm, text in contexts.items()}
        stats["repetition"] = repetition
        summaries.append(result.summary_text if result is not None else None)

        answer_model = create_chat_model(ANSWER_MODEL, app_config=app_config, attach_tracing=False)
        judge_model = create_chat_model(JUDGE_MODEL, app_config=app_config, attach_tracing=False) if judge else None
        semaphore = asyncio.Semaphore(config["concurrency"])
        jobs = [(arm, qa) for arm in arms if arm in contexts for qa in questions]
        with metered() as meter:
            outcomes = await asyncio.gather(*(_answer_one(answer_model, judge_model, semaphore, contexts[arm], qa) for arm, qa in jobs))
        stats["eval_calls"] = meter.as_dict()
        compactions.append(stats)
        for (arm, qa), outcome in zip(jobs, outcomes, strict=True):
            rows.append(
                {
                    "repetition": repetition,
                    "arm": arm,
                    "question_id": qa["id"],
                    "question_class": classes.get(qa["source_message_id"]),
                    "position": position_bucket(position[qa["source_message_id"]], len(messages)),
                    "q": qa["q"],
                    "gold": qa["gold"],
                    **outcome,
                }
            )
    return {"rows": rows, "compactions": compactions, "summaries": summaries, "policy": policy}


# ---------------------------------------------------------------- outputs


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_metadata(config: dict, config_path: Path, *, run_dir: Path, models: dict, arms: list[str], repetitions: int, judge: bool, synthetic: bool, policy: dict | None) -> dict:
    sources = sorted(ROOT.glob("*.py")) + [REPO / path for path in PRODUCTION_SOURCES]
    versions = {}
    for name in ("deerflow-harness", "langchain", "langchain-core", "langgraph", "langchain-openai"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "protocol": config["protocol"],
        "config": config,
        "config_sha256": sha256_file(config_path),
        "summarization_policy": policy,
        "models": models,
        "provider_env": list(ENV.values()),
        "arms": arms,
        "repetitions": repetitions,
        "judge": judge,
        "synthetic": synthetic,
        "started_at": datetime.now(UTC).isoformat(),
        "clock": "perf_counter",
        "git_revision": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "transcript_sha256": sha256_file(run_dir / LANGCHAIN_FILE),
        "questions_sha256": sha256_file(run_dir / "questions.json"),
        "prompts_sha256": {name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in PROMPTS.items()},
        "source_sha256": {str(path.relative_to(REPO)).replace("\\", "/"): sha256_file(path) for path in sources if path.exists()},
        "versions": versions,
    }


def prepare_run_dir(run_dir: Path | None, config: dict, *, transcript: Path | None, questions_path: Path | None) -> tuple[Path, list[AnyMessage], list[dict]]:
    """Create the run folder and write the transcript and questions it uses."""
    if run_dir is None:
        run_dir = next_run_dir(ROOT)
    else:
        run_dir.mkdir(parents=True, exist_ok=False)  # never mix runs
    if transcript is None:
        raw = synthetic_transcript(n_turns=config["synthetic"]["turns"], seed=config["synthetic"]["seed"])
        (run_dir / "synthetic_transcript.json").write_text(json.dumps({"messages": raw}, indent=2), encoding="utf-8")
        messages = to_langchain_messages(raw)
    else:
        messages = load_transcript_messages(transcript)
    dump_langchain_messages(messages, run_dir / LANGCHAIN_FILE)
    questions = load_questions(questions_path, messages) if questions_path else planted_fact_questions(messages)
    if not questions:
        raise ValueError("No questions: the transcript has no planted facts; pass --questions")
    (run_dir / "questions.json").write_text(json.dumps(questions, indent=2), encoding="utf-8")
    return run_dir, messages, questions


def write_results(run_dir: Path, outcome: dict, metadata: dict) -> dict:
    """``results.json`` is metadata-only; ``details.json`` holds text and gold."""
    report = summarize(outcome["rows"], outcome["compactions"])
    results = {"metadata": metadata, "report": report, "compactions": outcome["compactions"], "rows": [public_row(row) for row in outcome["rows"]]}
    (run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    details = {"summaries": outcome["summaries"], "rows": outcome["rows"]}
    (run_dir / "details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    return results


def _runtime_env(run_dir: Path):
    return patch.dict(os.environ, {"DEER_FLOW_HOME": str(run_dir / "runtime"), "LANGCHAIN_TRACING_V2": "false", "LANGSMITH_TRACING": "false"})


async def run_live(args) -> dict:
    settings = live_settings()
    config = load_config(args.config)
    arms = args.arms or config["arms"]
    run_dir, messages, questions = prepare_run_dir(args.run_dir, config, transcript=args.transcript, questions_path=args.questions)
    with _runtime_env(run_dir):
        outcome = await run_benchmark(messages=messages, questions=questions, config=config, model_entries=live_model_entries(config, settings), arms=arms, repetitions=args.repetitions, judge=args.judge)
    models = {"summary": settings["summary_model"], "answer": settings["answer_model"], "judge": settings["judge_model"] if args.judge else None}
    metadata = run_metadata(config, args.config, run_dir=run_dir, models=models, arms=arms, repetitions=args.repetitions, judge=args.judge, synthetic=args.transcript is None, policy=outcome["policy"])
    results = write_results(run_dir, outcome, metadata)
    results["run_dir"] = str(run_dir)
    return results


async def plan(args) -> dict:
    """Offline: compact with the stub summarizer and report the partition only."""
    config = load_config(args.config)
    if args.transcript is None:
        messages = to_langchain_messages(synthetic_transcript(n_turns=config["synthetic"]["turns"], seed=config["synthetic"]["seed"]))
    else:
        messages = load_transcript_messages(args.transcript)
    questions = load_questions(args.questions, messages) if args.questions else planted_fact_questions(messages)
    app_config = build_app_config(config, stub_model_entries()(0))
    middleware = build_middleware(app_config, config)
    compaction = await compact(middleware, messages, thread_id="bench-plan")
    stats = compaction_stats(middleware, messages, compaction)
    result = compaction["result"]
    classes = classify(messages, result) if result is not None else {}
    token_triggers = [value for kind, value in config["summarization"]["trigger"] if kind == "tokens"]
    return {
        "messages": len(messages),
        "questions": len(questions),
        "question_classes": dict(Counter(classes.get(qa["source_message_id"], "not_compacted") for qa in questions)),
        "message_classes": dict(Counter(classes.values())),
        "token_trigger": min(token_triggers) if token_triggers else None,
        "would_auto_trigger": bool(token_triggers) and stats["before_tokens"] >= min(token_triggers),
        "summary_requests": stats["summary_calls"]["requests"],
        "status": stats["status"],
        "before_tokens": stats["before_tokens"],
        "after_tokens": stats.get("after_tokens"),
        "full_context_chars": len(build_contexts(messages, compaction, ["full"])["full"]),
        "summarization": config["summarization"],
        "compacted_arms": list(COMPACTED_ARMS),
    }
