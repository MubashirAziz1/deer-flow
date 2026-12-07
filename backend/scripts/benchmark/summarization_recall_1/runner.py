"""Compaction eval runner.

Pipeline per transcript:
  1. Load + cap the transcript.
  2. Generate (or load cached) recall questions from the region that will be
     summarized away under the CURRENT configurations.
  3. For each configuration: compress, then answer each question with ONLY the
     compressed context, using a single LLM call per question.
  4. Judge answers against gold with an LLM judge (sees gold; answerer
     does not).
  5. Write per-policy results JSON for report.py.

Run from repo root with the project venv (needs a configured provider).
"""
from __future__ import annotations

import asyncio
import argparse
import copy
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace
import time

from fixtures import load_transcript
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.messages import BaseMessage, HumanMessage



QUESTION_PROMPT = """You are building a factual recall exam from an AI-agent work session transcript.

Write {n} questions that test SPECIFIC, VERIFIABLE facts from the transcript below: identifiers (PR numbers, file paths, error messages, commit subjects), decisions and their reasons, user instructions, and outcomes. Rules:
- Every answer must appear literally in the transcript.
- No questions about the system prompt or generic behavior.
- Spread questions across the WHOLE span (early, middle, late).
- Prefer facts that matter for continuing the work (what was decided, what failed, what the user asked for).

Return STRICT JSON: a list of {{"q": "...", "gold": "...", "where": "<short quote locating the answer>"}}.
"""

ANSWER_PROMPT = """You are an AI agent resuming a work session. Below is your CURRENT conversation context (it may include a compaction summary of earlier work). Answer the question using ONLY this context. If the context does not contain the answer, say exactly "NOT IN CONTEXT" and give your best guess after a semicolon.

CONTEXT:
{context}

Answer in one or two sentences."""


JUDGE_PROMPT = """Score this answer against the gold answer. Reply with STRICT JSON: {{"score": 2|1|0, "why": "..."}}.
2 = factually matches gold (wording may differ)
1 = partially correct or hedged-but-right ("NOT IN CONTEXT; guess X" where X is right scores 1)
0 = wrong, or "NOT IN CONTEXT" with a wrong/no guess

QUESTION: {question}
GOLD: {gold} """

def _call(system_prompt: str, user_prompt: str, max_tokens: int = 2000) -> str:
    from deerflow.utils.oneshot_llm import run_oneshot_llm
    from deerflow.config import get_app_config

    app_config = get_app_config()
    resp = asyncio.run(run_oneshot_llm(
        system_instruction=system_prompt,
        user_content = user_prompt,
        run_name="questions-generation",
        app_config= app_config
    ))
    # usage = getattr(resp, "usage", None)
    # if usage is not None:
    #     EVAL_USAGE["calls"] += 1
    #     EVAL_USAGE["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
    #     EVAL_USAGE["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
    #     details = getattr(usage, "prompt_tokens_details", None)
    #     EVAL_USAGE["cached_tokens"] += int(getattr(details, "cached_tokens", 0) or 0) if details else 0
    # if hasattr(resp, "choices"):
    #     return resp.choices[0].message.content or ""
    return resp if isinstance(resp, str) else str(resp)

def _extract_json(text: str):
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("["), text.find("{")) if i >= 0], default=0)
    return json.loads(text[start:])


def serialize_for_exam(messages: list[BaseMessage], char_cap: int = 600_000) -> str:
    _ROLE_NAMES = {"human": "user", "ai": "assistant", "tool": "tool"}
    parts = []
    for m in messages:
        role = _ROLE_NAMES.get(m.type)
        if role is None:  # system messages and anything else are skipped, as in the original
            continue
        c = m.content
        if not c:
            continue
        parts.append(f"[{role}] {c}")
    text = "\n\n".join(parts)
    if len(text) > char_cap:
        half = char_cap // 2
        text = text[:half] + "\n\n...[middle elided for exam generation]...\n\n" + text[-half:]
    return text

def summarized_region(compressor_module, messages: list, force: bool = True) -> list:
    """Return the messages the configured middleware would summarize away.

    Calls ``_prepare_compaction`` from the DeerflowSummarizationMiddleware, which makes no LLM call. The
    result is the region after the cutoff and after the rescue of system messages.
    """

    prepared = compressor_module._prepare_compaction({"messages": messages}, force=force, runtime=None)
    if prepared is None:
        return []
    messages_to_summarize, _preserved_messages, _previous_summary, _total_tokens = prepared
    return messages_to_summarize


def generate_questions(messages, n: int, cache_path: Path) -> list:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    from deerflow.agents.middlewares.summarization_middleware import create_summarization_middleware

    df_summarization_middleware = create_summarization_middleware(skip_memory_flush=True, archive_task_history=False)
    if df_summarization_middleware  is None:
        raise RuntimeError("summarization is disabled in config.yaml, or no summary model could be built")
    
    region = summarized_region(df_summarization_middleware, messages)
    text = serialize_for_exam(region)
    raw = _call(QUESTION_PROMPT.format(n=n), text, max_tokens=4000)
    questions = _extract_json(raw)[:n]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(questions, indent=1), encoding="utf-8")
    return questions


def _summarize(messages: list) -> list:

    from deerflow.agents.middlewares.summarization_middleware import create_summarization_middleware
    from deerflow.agents.middlewares.message_utils import insert_after_leading_system_messages

    state = {"messages": list(messages), "summary_text": None}
    runtime = SimpleNamespace(context={"thread_id": "summarization-recall-bench", "user_id": "bench"})

    df_summarization_middleware = create_summarization_middleware(skip_memory_flush=True, archive_task_history=False)
    result = df_summarization_middleware.compact_state(state, runtime, force=True, raise_on_failure=True)

    messages = insert_after_leading_system_messages(
        list(result.preserved_messages),
        [HumanMessage(content=result.summary_text)],
    )
    return messages

def run(messages: list, questions, cache_path: Path) -> dict:
    """ Pass the transcript through DeerFlowSummarizationMiddleware and return the compacted context. """
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    
    before = copy.deepcopy(messages)
    t0 = time.time()
    compressed = _summarize(messages)
    elapsed = time.time() - t0

    context_text = serialize_for_exam(compressed, char_cap=900_000)
    results = []
    for qa in questions:
        answer = _call(ANSWER_PROMPT.format(context=context_text), qa["q"], max_tokens=400)
        verdict_raw = _call(JUDGE_PROMPT.format(question=qa["q"], gold=qa["gold"]), answer, max_tokens=300)
        try:
            verdict = _extract_json(verdict_raw)
        except Exception:
            verdict = {"score": 0, "why": f"judge parse failure: {verdict_raw[:100]}"}
        entry = {"q": qa["q"], "gold": qa["gold"], "answer": answer, **verdict}
        results.append(entry)

    scored = [r["score"] for r in results]
    summary = {
        "before_tokens": count_tokens_approximately(before),
        "after_tokens": count_tokens_approximately(compressed),
        "after_msgs": len(compressed),
        "compress_seconds": round(elapsed, 1),
        "recall_pct": round(100 * sum(scored) / (2 * len(scored)), 1) if scored else 0.0,
        "scores": scored,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"summary": summary, "results": results}, indent=1), encoding="utf-8")
    return summary


def score_arm(policy: str, context_text: str, questions: list, before_tokens: int, after_tokens: int, out_dir: Path) -> dict:
    """Answer every question from ``context_text`` alone, judge it against gold and write ``<policy>.json``."""
    results = []
    for qa in questions:
        answer = _call(ANSWER_PROMPT.format(context=context_text), qa["q"], max_tokens=400)
        verdict_raw = _call(JUDGE_PROMPT.format(question=qa["q"], gold=qa["gold"]), answer, max_tokens=300)
        try:
            verdict = _extract_json(verdict_raw)
        except Exception:
            verdict = {"score": 0, "why": "judge parse failure"}
        results.append({"q": qa["q"], "gold": qa["gold"], **verdict, "answer": answer})
    scored = [r["score"] for r in results]
    summary = {
        "policy": policy,
        "before_tokens": before_tokens,
        "after_tokens": after_tokens,
        "recall_pct": round(100 * sum(scored) / (2 * len(scored)), 1) if scored else 0.0,
        "scores": scored,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{policy}.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--cap-tokens", type=int, default=500_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--questions", type=int, default=15)
    ap.add_argument("--also-uncompacted", action="store_true")
    args = ap.parse_args()

    # LangChain messages, capped with the middleware's default token counter.
    messages = load_transcript(args.transcript, cap_tokens=args.cap_tokens)
    out_dir = Path(args.out)
    tid = hashlib.md5(f"{args.transcript}@{args.cap_tokens}".encode(), usedforsecurity=False).hexdigest()[:10]
    qcache = out_dir / f"questions-{tid}.json"
    questions = generate_questions(messages, args.questions, qcache)
    before_tokens = count_tokens_approximately(messages)
    print(f"loaded {len(messages)} messages ({before_tokens} tokens) from {args.transcript}; {len(questions)} questions")

    summaries = []
    if args.also_uncompacted:
        # Control: the same questions answered from the full transcript, no compression.
        summaries.append(score_arm("uncompacted_control", serialize_for_exam(messages, char_cap=900_000), questions, before_tokens, before_tokens, out_dir))

    compacted_context = run(messages, questions, out_dir / f"compacted-{tid}.json")
    summaries.append(compacted_context)
   
    (out_dir / f"scorecard-{tid}.json").write_text(json.dumps(summaries, indent=1), encoding="utf-8")

if __name__ == "__main__":
    main()