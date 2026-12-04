"""Convert a run's synthetic transcript into LangChain messages.

The dict format is the Hermes chat shape (``{"messages": [{"role": ...}]}``).
Converted transcripts are stored with LangChain's ``messages_to_dict`` and
loaded with ``messages_from_dict``. Every message gets a stable ID
(``m0000``, ``m0001``, ...) so questions can name the message that holds
their answer and compaction results can be classified by ID.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)

BASE_DIR = Path(__file__).resolve().parent
LANGCHAIN_FILE = "langchain_messages.json"


def message_id(index: int) -> str:
    return f"m{index:04d}"


def latest_run_dir(base: Path = BASE_DIR) -> Path:
    runs = sorted(p for p in base.glob("run_[0-9]*") if p.is_dir() and p.name[4:].isdigit())
    if not runs:
        raise SystemExit(f"No run_NN folder under {base}; run synthetic_transcript.py first.")
    return max(runs, key=lambda p: int(p.name[4:]))


def to_langchain_messages(raw: list[dict[str, Any]]) -> list[AnyMessage]:
    """Map Hermes-style transcript dicts to LangChain messages with stable IDs."""
    out: list[AnyMessage] = []
    for index, m in enumerate(raw):
        role, content, mid = m["role"], m.get("content") or "", message_id(index)
        if role == "system":
            out.append(SystemMessage(content=content, id=mid))
        elif role == "user":
            out.append(HumanMessage(content=content, id=mid))
        elif role == "assistant":
            tool_calls = [
                {
                    "name": tc["function"]["name"],
                    "args": json.loads(tc["function"]["arguments"]),
                    "id": tc["id"],
                    "type": "tool_call",
                }
                for tc in m.get("tool_calls") or []
            ]
            out.append(AIMessage(content=content, tool_calls=tool_calls, id=mid))
        elif role == "tool":
            out.append(ToolMessage(content=content, tool_call_id=m["tool_call_id"], id=mid))
        else:
            raise ValueError(f"Unknown role: {role!r}")
    return out


def dump_langchain_messages(messages: list[AnyMessage], path: str | Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(messages_to_dict(messages), indent=2), encoding="utf-8")
    return path


def load_langchain_messages(path: str | Path) -> list[AnyMessage]:
    """Load a ``langchain_messages.json`` (``messages_to_dict`` format)."""
    return messages_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def load_transcript_messages(path: str | Path) -> list[AnyMessage]:
    """Load either transcript format and return LangChain messages.

    A ``messages_to_dict`` list loads as is; a Hermes dict transcript is
    converted. Messages without an ID get their positional stable ID.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list) and all(isinstance(item, dict) and "type" in item and "data" in item for item in data):
        messages = messages_from_dict(data)
        for index, message in enumerate(messages):
            if not message.id:
                message.id = message_id(index)
        return messages
    raw = data["messages"] if isinstance(data, dict) else data
    return to_langchain_messages(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a run's synthetic transcript to LangChain messages.")
    parser.add_argument("--run-dir", type=Path, default=None, help="run folder to read and write (default: latest run_NN)")
    args = parser.parse_args()

    run_dir = args.run_dir or latest_run_dir()
    raw = json.loads((run_dir / "synthetic_transcript.json").read_text(encoding="utf-8"))["messages"]
    messages = to_langchain_messages(raw)
    out = dump_langchain_messages(messages, run_dir / LANGCHAIN_FILE)
    print(f"Wrote {len(messages)} LangChain messages to {out}")


if __name__ == "__main__":
    main()
