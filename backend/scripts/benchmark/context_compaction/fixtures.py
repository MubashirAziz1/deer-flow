"""Transcript fixtures for the compaction eval harness.

Real transcripts are supplied by path (never committed). This module loads
them, estimates tokens the same way the harness scores them.
"""

from __future__ import annotations

import json
from typing import Any


def estimate_tokens(msg: dict[str, Any]) -> int:
    """Chars/4 estimate, matching the harness's scoring convention."""
    total = len(msg.get("content") or "") if isinstance(msg.get("content"), str) else 0
    tc = msg.get("tool_calls")
    if tc:
        total += len(json.dumps(tc, default=str))
    return total // 4


def total_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(estimate_tokens(m) for m in messages)


def load_transcript(path: str, cap_tokens: int | None = None) -> list[dict[str, Any]]:
    """Load a transcript JSON ({"messages": [...]}) and optionally cap it.

    The cap takes the chronological prefix, then drops trailing assistant
    tool_calls whose results were cut off so the input is well-formed.
    """
    data = json.load(open(path, encoding="utf-8"))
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
