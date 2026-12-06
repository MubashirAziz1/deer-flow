"""Compact, build the model-visible context, answer and judge.

The question, answer, judge and search-query prompts, the 2/1/0 scoring and
the FTS5 ``session_search`` simulation are taken from
``hermes-agent/evals/compaction/runner.py`` so the two scorecards compare.

DeerFlow differences handled here:

- Compaction is ``DeerFlowSummarizationMiddleware.acompact_state(force=True)``.
  It returns the exact partition, so the question region is
  ``messages_to_summarize`` instead of a re-derived tail cut.
- The summary is not a message. Production shows it to the model through
  ``DurableContextMiddleware`` as escaped, length-bounded hidden data, so the
  scored context is ``_render_durable_context_data(summary)`` followed by the
  preserved messages.
"""

# The prompts are Hermes' text kept byte for byte; wrapping them would change the prompt.
# ruff: noqa: E501

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tracers.context import register_configure_hook

from deerflow.agents.middlewares.durable_context_middleware import _render_durable_context_data
from deerflow.agents.middlewares.summarization_middleware import ContextCompactionResult, DeerFlowSummarizationMiddleware, SummaryGenerationError
from deerflow.agents.task_continuity.archive import records

Ask = Callable[[str], Awaitable[str]]

QUESTION_PROMPT = """You are building a factual recall exam from an AI-agent work session transcript.

Write {n} questions that test SPECIFIC, VERIFIABLE facts from the transcript below: identifiers (PR numbers, file paths, error messages, commit subjects), decisions and their reasons, user instructions, and outcomes. Rules:
- Every answer must appear literally in the transcript.
- No questions about the system prompt or generic behavior.
- Spread questions across the WHOLE span (early, middle, late).
- Prefer facts that matter for continuing the work (what was decided, what failed, what the user asked for).

Return STRICT JSON: a list of {{"q": "...", "gold": "...", "where": "<short quote locating the answer>"}}.

TRANSCRIPT:
{transcript}
"""

ANSWER_PROMPT = """You are an AI agent resuming a work session. Below is your CURRENT conversation context (it may include a compaction summary of earlier work). Answer the question using ONLY this context. If the context does not contain the answer, say exactly "NOT IN CONTEXT" and give your best guess after a semicolon.

CONTEXT:
{context}

QUESTION: {question}

Answer in one or two sentences."""

JUDGE_PROMPT = """Score this answer against the gold answer. Reply with STRICT JSON: {{"score": 2|1|0, "why": "..."}}.
2 = factually matches gold (wording may differ)
1 = partially correct or hedged-but-right ("NOT IN CONTEXT; guess X" where X is right scores 1)
0 = wrong, or "NOT IN CONTEXT" with a wrong/no guess

QUESTION: {question}
GOLD: {gold}
ANSWER: {answer}"""

SEARCH_QUERY_PROMPT = """You are an AI agent resuming a work session. Your context (below) includes a compaction summary noting that the full pre-compaction history is recoverable via history_search. You need to answer a question and the answer may not be in your current context.

Write the best search query (3-8 keywords, no boolean syntax) to find the answer in the archived session history. Reply with ONLY the query string.

CONTEXT (may be relevant):
{context_hint}

QUESTION: {question}"""

ANSWER_WITH_RECOVERY_PROMPT = """You are an AI agent resuming a work session. Below is your CURRENT conversation context (including a compaction summary), plus the results of a history_search you just ran against the archived pre-compaction history. Answer the question using both. If neither contains the answer, say exactly "NOT IN CONTEXT" and give your best guess after a semicolon.

CONTEXT:
{context}

HISTORY_SEARCH RESULTS:
{search_results}

QUESTION: {question}

Answer in one or two sentences."""

PROMPTS = {"question": QUESTION_PROMPT, "answer": ANSWER_PROMPT, "judge": JUDGE_PROMPT, "search_query": SEARCH_QUERY_PROMPT, "answer_with_recovery": ANSWER_WITH_RECOVERY_PROMPT}

_ROLE = {HumanMessage: "user", AIMessage: "assistant", ToolMessage: "tool"}


def runtime_for(thread_id: str) -> SimpleNamespace:
    """The runtime shape the middleware reads: only ``context['thread_id']``.

    Use a distinct thread id per arm and repetition: a 64-step cap breach starts
    a five-minute cooldown keyed by thread.
    """
    return SimpleNamespace(context={"thread_id": thread_id})


def serialize_for_exam(messages: Sequence[AnyMessage], char_cap: int = 600_000) -> str:
    """``[role] content`` lines, system messages skipped, as in Hermes."""
    parts = []
    for m in messages:
        if isinstance(m, SystemMessage):
            continue
        role = next((name for cls, name in _ROLE.items() if isinstance(m, cls)), m.type)
        text = m.content if isinstance(m.content, str) else "\n".join(str(b.get("text", "")) if isinstance(b, dict) else str(b) for b in m.content)
        if text:
            parts.append(f"[{role}] {text}")
    text = "\n\n".join(parts)
    if len(text) > char_cap:
        half = char_cap // 2
        text = text[:half] + "\n\n...[middle elided for exam generation]...\n\n" + text[-half:]
    return text


def render_context(result: ContextCompactionResult, char_cap: int = 700_000) -> str:
    """What the next model call sees: rendered durable data, then the kept messages."""
    summary_block = _render_durable_context_data(result.summary_text, [], [])
    return summary_block + "\n\n" + serialize_for_exam(result.preserved_messages, char_cap=char_cap)


def plan_partition(middleware: DeerFlowSummarizationMiddleware, messages: list[AnyMessage], thread_id: str) -> tuple[list[AnyMessage], list[AnyMessage], int] | None:
    """The production partition without an LLM call: (summarized, preserved, counted tokens)."""
    prepared = middleware._prepare_compaction({"messages": list(messages), "summary_text": None}, force=True, runtime=runtime_for(thread_id))
    if prepared is None:
        return None
    summarized, preserved, _previous, total_tokens = prepared
    return summarized, preserved, total_tokens


class LLMMeter(UsageMetadataCallbackHandler):
    """Per-model token totals (the parent class) plus a count of completed LLM calls."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def on_llm_end(self, response, **kwargs) -> None:  # type: ignore[override]
        self.calls += 1
        super().on_llm_end(response, **kwargs)

    def usage(self) -> dict[str, dict[str, int]]:
        return {model: {k: int(meta.get(k) or 0) for k in ("input_tokens", "output_tokens", "total_tokens")} for model, meta in self.usage_metadata.items()}


_meter_var: ContextVar[LLMMeter | None] = ContextVar("summarization_recall_meter", default=None)
register_configure_hook(_meter_var, inheritable=True)


@contextmanager
def metered() -> Iterator[LLMMeter]:
    """Attach an ``LLMMeter`` to every LangChain model call in this context, as Hermes' ``_AuxMeter`` does."""
    meter = LLMMeter()
    token = _meter_var.set(meter)
    try:
        yield meter
    finally:
        _meter_var.reset(token)


@dataclass
class Compaction:
    result: ContextCompactionResult | None
    error: str | None
    seconds: float
    llm_calls: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    summary_passes: int = 0


async def compact(middleware: DeerFlowSummarizationMiddleware, messages: list[AnyMessage], thread_id: str) -> Compaction:
    """Run production compaction once; failures are recorded, never scored as zero recall."""
    state = {"messages": list(messages), "summary_text": None}
    t0 = time.monotonic()
    with metered() as meter:
        try:
            result = await middleware.acompact_state(state, runtime_for(thread_id), force=True, raise_on_failure=True)
            error = None if result is not None else "nothing_to_compact"
        except SummaryGenerationError as exc:
            result, error = None, f"summary_generation_failed: {exc}"
    return Compaction(result=result, error=error, seconds=round(time.monotonic() - t0, 2), llm_calls=meter.calls, usage=meter.usage(), summary_passes=middleware.summary_call_count)


def keyword_search(archive: list[dict[str, Any]], query: str, top_k: int = 4, excerpt_chars: int = 2500) -> str:
    """Hermes' session_search simulation: in-memory SQLite FTS5 with BM25 over the archived region.

    ``archive`` rows come from ``task_continuity.archive.records`` so the text is
    serialized the way DeerFlow's own history archive stores it.
    """
    terms = [t.lower() for t in re.findall(r"[A-Za-z0-9_#./-]{3,}", query)]
    if not terms:
        return "(no results)"
    rows = [(i, r["role"], r["text"]) for i, r in enumerate(archive) if len(r["text"]) >= 20]
    hits = []
    try:
        db = sqlite3.connect(":memory:")
        db.execute("CREATE VIRTUAL TABLE arch USING fts5(content, role UNINDEXED, idx UNINDEXED)")
        db.executemany("INSERT INTO arch (content, role, idx) VALUES (?, ?, ?)", [(c, r, i) for i, r, c in rows])
        fts_query = " OR ".join('"' + t.replace('"', "") + '"' for t in terms)
        cur = db.execute(
            "SELECT idx, role, content, snippet(arch, 0, '', '', ' … ', 40) FROM arch WHERE arch MATCH ? ORDER BY bm25(arch) LIMIT ?",
            (fts_query, top_k),
        )
        for idx, role, content, snip in cur.fetchall():
            lc = content.lower()
            first = min((lc.find(t) for t in terms if lc.find(t) >= 0), default=0)
            start = max(0, first - excerpt_chars // 4)
            hits.append(f"--- result (message #{idx}, role={role}) ---\n[match: {snip[:200]}]\n" + content[start : start + excerpt_chars])
        db.close()
    except sqlite3.OperationalError:
        scored = []
        for i, r, c in rows:
            score = sum(c.lower().count(t) for t in terms) / (1 + len(c) / 4000)
            if score > 0:
                scored.append((score, i, r, c))
        scored.sort(key=lambda x: -x[0])
        for _score, i, r, c in scored[:top_k]:
            lc = c.lower()
            first = min((lc.find(t) for t in terms if lc.find(t) >= 0), default=0)
            start = max(0, first - excerpt_chars // 4)
            hits.append(f"--- result (message #{i}, role={r}) ---\n" + c[start : start + excerpt_chars])
    return "\n\n".join(hits) if hits else "(no results)"


def extract_json(text: str) -> Any:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("["), text.find("{")) if i >= 0], default=0)
    return json.loads(text[start:])


async def generate_questions(ask: Ask, region: Sequence[AnyMessage], n: int, cache_path: Path) -> list[dict[str, str]]:
    """LLM-written questions from the summarized region, cached per transcript."""
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    raw = await ask(QUESTION_PROMPT.format(n=n, transcript=serialize_for_exam(region)))
    questions = [q for q in extract_json(raw) if isinstance(q, dict) and q.get("q") and q.get("gold")][:n]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(questions, indent=1, ensure_ascii=False), encoding="utf-8")
    return questions


async def judge(ask: Ask, qa: dict[str, str], answer: str) -> dict[str, Any]:
    raw = await ask(JUDGE_PROMPT.format(question=qa["q"], gold=qa["gold"], answer=answer))
    try:
        verdict = extract_json(raw)
        score = int(verdict.get("score", 0))
        return {"score": score if score in (0, 1, 2) else 0, "why": str(verdict.get("why", ""))}
    except (ValueError, AttributeError, TypeError):
        return {"score": 0, "why": f"judge parse failure: {raw[:100]}"}


async def answer_question(ask: Ask, context: str, qa: dict[str, str], archive: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Closed book when ``archive`` is None; otherwise one search round-trip first."""
    entry: dict[str, Any] = {"q": qa["q"], "gold": qa["gold"]}
    if archive is None:
        answer = await ask(ANSWER_PROMPT.format(context=context, question=qa["q"]))
    else:
        hint = context[:60_000] + "\n...\n" + context[-8_000:]
        query = (await ask(SEARCH_QUERY_PROMPT.format(context_hint=hint, question=qa["q"]))).strip().strip('"')
        entry["search_query"] = query
        answer = await ask(ANSWER_WITH_RECOVERY_PROMPT.format(context=context, search_results=keyword_search(archive, query), question=qa["q"]))
    entry["answer"] = answer
    entry.update(await judge(ask, qa, answer))
    return entry


async def score_arm(ask: Ask, context: str, questions: list[dict[str, str]], *, archive: list[dict[str, Any]] | None, concurrency: int) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(concurrency)

    async def one(qa: dict[str, str]) -> dict[str, Any]:
        async with semaphore:
            entry = await answer_question(ask, context, qa, archive)
        entry["gold_in_context"] = qa["gold"].lower() in context.lower()
        return entry

    return list(await asyncio.gather(*(one(qa) for qa in questions)))


def recall_pct(results: list[dict[str, Any]]) -> float | None:
    scores = [r["score"] for r in results]
    return round(100 * sum(scores) / (2 * len(scores)), 1) if scores else None


def archive_rows(result: ContextCompactionResult) -> list[dict[str, Any]]:
    """The archived region as DeerFlow's task-history archive would store it."""
    return records(list(result.messages_to_summarize))
