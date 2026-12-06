"""Transcript loading, conversion to LangChain messages, and the synthetic fixture.

Input is the Hermes eval shape: ``{"messages": [...]}`` (or a bare list) of
OpenAI-style chat dicts. Token figures use the Hermes chars/4 convention so
scorecards from both harnesses compare like for like.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage

_DEPLOY_CODE = re.compile(r"The deploy code for region (\d+) is (Z\d+)\.")


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part if isinstance(part, str) else str(part.get("text") or "") for part in content if isinstance(part, (str, dict)))
    return ""


def estimate_tokens(msg: dict[str, Any]) -> int:
    total = len(_text(msg.get("content")))
    if msg.get("tool_calls"):
        total += len(json.dumps(msg["tool_calls"], default=str))
    return total // 4


def load_transcript(path: Path, cap_tokens: int | None = None) -> list[dict[str, Any]]:
    """Load a transcript and keep its chronological prefix up to ``cap_tokens``.

    Trailing assistant tool calls whose results were cut off are dropped so the
    input stays well-formed, as in the Hermes harness.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    msgs = data["messages"] if isinstance(data, dict) else data
    if cap_tokens is None:
        return msgs
    prefix: list[dict[str, Any]] = []
    running = 0
    for m in msgs:
        t = estimate_tokens(m)
        if running + t > cap_tokens and len(prefix) > 10:
            break
        prefix.append(m)
        running += t
    while prefix and prefix[-1].get("tool_calls"):
        prefix.pop()
    return prefix


def _tool_call(call: dict[str, Any], index: int) -> dict[str, Any]:
    function = call.get("function") or {}
    raw_args = function.get("arguments", call.get("args", {}))
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            args = {"_raw": raw_args}
    else:
        args = raw_args if isinstance(raw_args, dict) else {"_raw": raw_args}
    if not isinstance(args, dict):
        args = {"_raw": args}
    return {"id": str(call.get("id") or f"call_{index}"), "name": str(function.get("name") or call.get("name") or "tool"), "args": args, "type": "tool_call"}


def to_langchain(messages: list[dict[str, Any]]) -> list[AnyMessage]:
    """Convert chat dicts to LangChain messages with stable ids ``m00000``..."""
    out: list[AnyMessage] = []
    for index, m in enumerate(messages):
        mid = f"m{index:05d}"
        role = m.get("role")
        text = _text(m.get("content"))
        if role == "system":
            out.append(SystemMessage(content=text, id=mid))
        elif role == "user":
            out.append(HumanMessage(content=text, id=mid))
        elif role == "assistant":
            calls = [_tool_call(c, i) for i, c in enumerate(m.get("tool_calls") or []) if isinstance(c, dict)]
            out.append(AIMessage(content=text, tool_calls=calls, id=mid))
        elif role == "tool":
            out.append(ToolMessage(content=text, tool_call_id=str(m.get("tool_call_id") or "unknown"), name=m.get("name"), id=mid))
    return out


def synthetic_transcript(n_turns: int = 60, seed: int = 7) -> list[dict[str, Any]]:
    """The Hermes smoke fixture: every 10th turn plants a deploy code."""
    rng = random.Random(seed)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a test agent."},
        {"role": "user", "content": "Work through the checklist and remember the codes."},
    ]
    for i in range(n_turns):
        fact = f" The deploy code for region {i // 10} is Z{rng.randint(1000, 9999)}." if i % 10 == 0 else ""
        msgs.append(
            {
                "role": "assistant",
                "content": f"Working on step {i}.{fact}",
                "tool_calls": [{"id": f"c{i}", "function": {"name": "terminal", "arguments": json.dumps({"command": f"echo step {i}"})}}],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": ("step output " * 200) + f"result-{i}"})
    msgs.append({"role": "assistant", "content": "Checklist complete."})
    return msgs


def write_synthetic(path: Path, *, turns: int, seed: int) -> dict[str, Any]:
    """Write the fixture as a Hermes-shaped transcript plus ``<name>.questions.json``."""
    messages = synthetic_transcript(n_turns=turns, seed=seed)
    questions = planted_questions(messages)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"messages": messages}, indent=1), encoding="utf-8")
    questions_path = path.with_name(path.stem + ".questions.json")
    questions_path.write_text(json.dumps(questions, indent=1), encoding="utf-8")
    return {"transcript": str(path), "questions": str(questions_path), "messages": len(messages), "planted_facts": len(questions), "tokens": sum(estimate_tokens(m) for m in messages)}


def planted_questions(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Deterministic questions for the synthetic fixture; no LLM needed."""
    questions = []
    for m in messages:
        for region, code in _DEPLOY_CODE.findall(_text(m.get("content"))):
            questions.append({"q": f"What is the deploy code for region {region}?", "gold": code, "where": f"region {region} is {code}"})
    return questions
