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

import argparse
import copy
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from fixtures import load_transcript
from langchain_core.messages.utils import count_tokens_approximately



def summarized_region(compressor_module, messages: list, force: bool = True) -> list:
    """Return the messages the configured middleware would summarize away.

    Calls ``_prepare_compaction`` from the DeerflowSummarizationMiddleware, which makes no LLM call. The
    result is the region after the cutoff and after the rescue of system
    messages.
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
    if middleware is None:
        raise RuntimeError("summarization is disabled in config.yaml, or no summary model could be built")
    region = summarized_region(df_summarization_middleware, messages)
    # text = serialize_for_exam(region)
    # raw = _call(QUESTION_PROMPT.format(n=n, transcript=text), max_tokens=4000)
    # questions = _extract_json(raw)[:n]
    # cache_path.parent.mkdir(parents=True, exist_ok=True)
    # cache_path.write_text(json.dumps(questions, indent=1), encoding="utf-8")
    return questions

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--cap-tokens", type=int, default=500_000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # LangChain messages, capped with the middleware's default token counter.
    messages = load_transcript(args.transcript, cap_tokens=args.cap_tokens)
    out_dir = Path(args.out)
    tid = hashlib.md5(f"{args.transcript}@{args.cap_tokens}".encode(), usedforsecurity=False).hexdigest()[:10]
    qcache = out_dir / f"questions-{tid}.json"
    summarized = summarized_region(messages)
    print(messages)
    print("--------------------------------")
    print(summarized)
    #questions = generate_questions(messages, args.questions, qcache)
    print(f"loaded {len(messages)} messages ({count_tokens_approximately(messages)} tokens) from {args.transcript}")


    # ap.add_argument("--policies", default="current+recovery",
    #                 help="comma-separated arms; <name>+recovery = production path (summary + one session_search round-trip). Bare <name> is closed-book, opt-in only.")
    # ap.add_argument("--questions", type=int, default=15)
    # ap.add_argument("--out", required=True)
    # ap.add_argument("--also-uncompacted", action="store_true")
    # args = ap.parse_args()

    # messages = load_transcript(args.transcript, cap_tokens=args.cap_tokens)
    # out_dir = Path(args.out)
    # tid = hashlib.md5(f"{args.transcript}@{args.cap_tokens}".encode(), usedforsecurity=False).hexdigest()[:10]
    # qcache = out_dir / f"questions-{tid}.json"
    # questions = generate_questions(messages, args.questions, qcache)
    # print(f"{len(questions)} questions ready ({qcache})")

    # summaries = []
    # if args.also_uncompacted:
    #     # control: no compression at all — answer from the full transcript
    #     context_text = serialize_for_exam(messages, char_cap=900_000)
    #     results = []
    #     for qa in questions:
    #         answer = _call(ANSWER_PROMPT.format(context=context_text, question=qa["q"]), max_tokens=400)
    #         verdict_raw = _call(JUDGE_PROMPT.format(question=qa["q"], gold=qa["gold"], answer=answer), max_tokens=300)
    #         try:
    #             verdict = _extract_json(verdict_raw)
    #         except Exception:
    #             verdict = {"score": 0, "why": "judge parse failure"}
    #         results.append({"q": qa["q"], **verdict, "answer": answer})
    #     scored = [r["score"] for r in results]
    #     ctl = {
    #         "policy": "uncompacted_control",
    #         "before_tokens": total_tokens(messages),
    #         "after_tokens": total_tokens(messages),
    #         "recall_pct": round(100 * sum(scored) / (2 * len(scored)), 1),
    #         "scores": scored,
    #     }
    #     out_dir.mkdir(parents=True, exist_ok=True)
    #     (out_dir / "uncompacted_control.json").write_text(json.dumps({"summary": ctl, "results": results}, indent=1), encoding="utf-8")
    #     summaries.append(ctl)
    #     print(json.dumps(ctl, indent=1))

    # for name in args.policies.split(","):
    #     name = name.strip()
    #     with_recovery = name.endswith("+recovery")
    #     base = name[:-len("+recovery")] if with_recovery else name
    #     if base not in POLICIES:
    #         print(f"unknown policy {base}, skipping"); continue
    #     s = run_policy(base, POLICIES[base], messages, questions, out_dir,
    #                    with_recovery=with_recovery)
    #     summaries.append(s)
    #     print(json.dumps(s, indent=1))

    # (out_dir / "scorecard.json").write_text(json.dumps(summaries, indent=1), encoding="utf-8")
    # (out_dir / "eval_usage.json").write_text(json.dumps(EVAL_USAGE, indent=1), encoding="utf-8")
    # print(f"\nscorecard -> {out_dir}/scorecard.json")
    # print(f"eval LLM usage (questions+answers+judge): {EVAL_USAGE}")


if __name__ == "__main__":
    main()