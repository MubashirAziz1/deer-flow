"""Eval pipeline, one Hermes step per function.

1. Load and cap the transcript; convert to LangChain messages.
2. Questions: planted facts for the synthetic fixture, otherwise LLM-written
   from the region the question policy summarizes (cached).
3. Per arm and repetition: build a fresh production middleware, compact with
   ``force=True``, render the model-visible context.
4. Answer each question from that context only (``+recovery`` adds one
   history-search round-trip over the archived region) and judge against gold.
5. Write ``scorecard.json`` (counts only), ``details/`` (answers, local) and
   ``metadata.json``.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scripts.benchmark.summarization_recall import harness
from scripts.benchmark.summarization_recall.policies import POLICIES, build_middleware
from scripts.benchmark.summarization_recall.transcript import estimate_tokens, load_transcript, planted_questions, synthetic_transcript, to_langchain

PROTOCOL = "summarization-recall-v1"


@dataclass
class RunSettings:
    out_dir: Path
    arms: list[str]
    transcript: Path | None = None
    cap_tokens: int | None = 500_000
    synthetic_turns: int = 200
    synthetic_seed: int = 7
    questions: int = 15
    question_policy: str = "default"
    also_uncompacted: bool = False
    repetitions: int = 1
    concurrency: int = 4
    run_model: str | None = None
    summary_model: str | None = None
    eval_model: str | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def parse_arm(arm: str) -> tuple[str, bool]:
    recovery = arm.endswith("+recovery")
    base = arm[: -len("+recovery")] if recovery else arm
    if base not in POLICIES:
        raise ValueError(f"unknown policy {base!r}; known: {', '.join(POLICIES)}")
    return base, recovery


def _sha256(value: Any) -> str:
    data = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    return hashlib.sha256(data).hexdigest()


def _git_revision() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def load_input(settings: RunSettings) -> tuple[list[dict], bool]:
    """The synthetic fixture when no ``--transcript`` is given, else the capped transcript."""
    if settings.transcript is None:
        return synthetic_transcript(n_turns=settings.synthetic_turns, seed=settings.synthetic_seed), True
    return load_transcript(settings.transcript, cap_tokens=settings.cap_tokens), False


def plan(app_config: Any, settings: RunSettings) -> list[dict[str, Any]]:
    """Partition every arm's policy without calling a model (dry run)."""
    dicts, _synthetic = load_input(settings)
    messages = to_langchain(dicts)
    rows = []
    for arm in settings.arms:
        base, _recovery = parse_arm(arm)
        spec = POLICIES[base]
        middleware = build_middleware(app_config, spec, run_model=settings.run_model, summary_model=settings.summary_model)
        planned = harness.plan_partition(middleware, messages, thread_id=f"plan-{base}")
        row: dict[str, Any] = {"arm": arm, "messages": len(messages), "before_tokens": sum(estimate_tokens(m) for m in dicts)}
        if planned is None:
            row["error"] = "nothing_to_compact"
        else:
            summarized, preserved, counted = planned
            source_tokens = len(harness.serialize_for_exam(summarized, char_cap=10**12)) // 4
            trim = spec["trim_tokens_to_summarize"]
            row.update(
                summarized=len(summarized),
                preserved=len(preserved),
                middleware_counted_tokens=counted,
                summarized_tokens=source_tokens,
                trim_tokens_to_summarize=trim,
                # Carry uses at most half of each step, so source per step is between trim/2 and trim.
                summary_steps_range=None if trim is None else [-(-source_tokens // trim), -(-source_tokens // max(1, trim // 2))],
            )
            if trim is not None and -(-source_tokens // trim) > 64:
                row["warning"] = "over the 64-step cap at any carry size: compaction will fail"
        rows.append(row)
    return rows


async def run(app_config: Any, settings: RunSettings, *, ask: harness.Ask, now: Callable[[], str]) -> list[dict[str, Any]]:
    """Run every arm; returns the scorecard rows (also written to ``out_dir``)."""
    out = settings.out_dir
    (out / "details").mkdir(parents=True, exist_ok=True)
    dicts, synthetic = load_input(settings)
    messages = to_langchain(dicts)
    before_tokens = sum(estimate_tokens(m) for m in dicts)
    transcript_sha = _sha256(dicts)
    if synthetic:
        # Kept with the run so it can be inspected or passed back with --transcript.
        (out / "synthetic_transcript.json").write_text(json.dumps({"messages": dicts}, indent=1), encoding="utf-8")

    # Planted facts make questions deterministic and LLM-free. An exported
    # synthetic transcript passed back with --transcript keeps them too.
    questions = planted_questions(dicts)
    planted = bool(questions)
    if not planted:
        middleware = build_middleware(app_config, POLICIES[settings.question_policy], run_model=settings.run_model, summary_model=settings.summary_model)
        planned = harness.plan_partition(middleware, messages, thread_id=f"questions-{transcript_sha[:12]}")
        if planned is None:
            raise RuntimeError(f"policy {settings.question_policy!r} has nothing to summarize in this transcript")
        cache = out / f"questions-{transcript_sha[:12]}-{settings.question_policy}.json"
        questions = await harness.generate_questions(ask, planned[0], settings.questions, cache)
    if not questions:
        raise RuntimeError("no questions were produced")
    (out / "questions.json").write_text(json.dumps(questions, indent=1, ensure_ascii=False), encoding="utf-8")

    card: list[dict[str, Any]] = []
    eval_usage: dict[str, dict[str, Any]] = {}

    def add_usage(meter: harness.LLMMeter) -> None:
        eval_usage.setdefault("_calls", {"calls": 0})["calls"] += meter.calls
        for model, meta in meter.usage().items():
            total = eval_usage.setdefault(model, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
            for key in total:
                total[key] += meta[key]

    if settings.also_uncompacted:
        context = harness.serialize_for_exam(messages, char_cap=900_000)
        with harness.metered() as meter:
            results = await harness.score_arm(ask, context, questions, archive=None, concurrency=settings.concurrency)
        add_usage(meter)
        row = {"arm": "uncompacted_control", "repetition": 0, "before_tokens": before_tokens, "after_tokens": len(context) // 4, "recall_pct": harness.recall_pct(results), "scores": [r["score"] for r in results]}
        card.append(row)
        _write_detail(out, "uncompacted_control", 0, row, None, results)

    for arm in settings.arms:
        base, recovery = parse_arm(arm)
        for rep in range(settings.repetitions):
            middleware = build_middleware(app_config, POLICIES[base], run_model=settings.run_model, summary_model=settings.summary_model)
            compaction = await harness.compact(middleware, messages, thread_id=f"recall-{transcript_sha[:12]}-{arm}-{rep}-{now()}")
            row: dict[str, Any] = {
                "arm": arm,
                "repetition": rep,
                "before_tokens": before_tokens,
                "compress_seconds": compaction.seconds,
                "summary_passes": compaction.summary_passes,
                "summary_llm_calls": compaction.llm_calls,
                "summary_usage": compaction.usage,
                "error": compaction.error,
            }
            if compaction.result is None:
                row.update(after_tokens=None, recall_pct=None)
                card.append(row)
                _write_detail(out, arm, rep, row, None, [])
                continue
            result = compaction.result
            context = harness.render_context(result)
            archive = harness.archive_rows(result) if recovery else None
            with harness.metered() as meter:
                results = await harness.score_arm(ask, context, questions, archive=archive, concurrency=settings.concurrency)
            add_usage(meter)
            row.update(
                after_tokens=len(context) // 4,
                summarized_messages=len(result.messages_to_summarize),
                preserved_messages=len(result.preserved_messages),
                summary_chars=len(result.summary_text),
                middleware_counted_tokens=result.total_tokens,
                recall_pct=harness.recall_pct(results),
                recall_pct_gold_not_in_context=harness.recall_pct([r for r in results if not r["gold_in_context"]]),
                scores=[r["score"] for r in results],
            )
            card.append(row)
            _write_detail(out, arm, rep, row, result.summary_text, results)

    (out / "scorecard.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    (out / "eval_usage.json").write_text(json.dumps(eval_usage, indent=1), encoding="utf-8")
    metadata = {
        "protocol": PROTOCOL,
        "created_at": now(),
        "git_revision": _git_revision(),
        "python": platform.python_version(),
        "transcript": {
            "synthetic": synthetic,
            **({"synthetic_turns": settings.synthetic_turns, "synthetic_seed": settings.synthetic_seed} if synthetic else {"cap_tokens": settings.cap_tokens}),
            "sha256": transcript_sha,
            "messages": len(dicts),
            "before_tokens": before_tokens,
        },
        "questions": {"count": len(questions), "sha256": _sha256(questions), "source": "planted" if planted else f"llm:{settings.question_policy}"},
        "arms": settings.arms,
        "policies": {parse_arm(a)[0]: POLICIES[parse_arm(a)[0]] for a in settings.arms},
        "models": {"run": settings.run_model, "summary": settings.summary_model, "eval": settings.eval_model},
        "prompt_sha256": {name: _sha256(text.encode()) for name, text in harness.PROMPTS.items()},
        "repetitions": settings.repetitions,
        **settings.extra_metadata,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    return card


def _write_detail(out: Path, arm: str, rep: int, row: dict, summary: str | None, results: list[dict]) -> None:
    name = f"{arm.replace('+', '_')}_r{rep}.json"
    (out / "details" / name).write_text(json.dumps({"summary": row, "summary_text": summary, "results": results}, indent=1, ensure_ascii=False), encoding="utf-8")
