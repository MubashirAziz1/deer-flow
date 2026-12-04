"""One compaction pass through the production middleware, plus answer contexts.

The middleware comes from ``create_summarization_middleware`` and runs
``acompact_state(force=True, raise_on_failure=True)`` directly. Nothing here
goes through the Gateway, ``compact_thread_context`` or a checkpointer.

``rendered`` uses the private ``_render_durable_context_data`` from
``durable_context_middleware``; it imports cleanly, so no copy is kept. It
applies the production ``_SUMMARY_RENDER_CHAR_BUDGET`` head/tail bound.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.tracers.context import register_configure_hook

from deerflow.agents.middlewares.durable_context_middleware import _SUMMARY_RENDER_CHAR_BUDGET, _render_durable_context_data
from deerflow.agents.middlewares.summarization_middleware import DeerFlowSummarizationMiddleware, SummaryGenerationError, create_summarization_middleware
from deerflow.config.app_config import AppConfig
from deerflow.extensions.registry import ExtensionRegistry

SUMMARY_MODEL = "summary"
ANSWER_MODEL = "answer"
JUDGE_MODEL = "judge"
ARMS = ("raw", "rendered", "full", "none")
COMPACTED_ARMS = ("raw", "rendered")
QUESTION_CLASSES = ("summarized", "kept", "rescued", "dropped")
POSITIONS = ("early", "middle", "late")
_ROLES = {"human": "user", "ai": "assistant", "tool": "tool"}

# ---------------------------------------------------------------- metering

_METER: ContextVar[Meter | None] = ContextVar("context_compaction_bench_meter", default=None)
_HOOK_REGISTERED = False


class Meter(BaseCallbackHandler):
    """Counts chat-model requests and reported usage inside a ``metered()`` block."""

    run_inline = True

    def __init__(self) -> None:
        self.requests = 0
        self.errors = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_complete = True

    def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
        self.requests += 1

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
                if not usage:
                    self.usage_complete = False
                    continue
                self.input_tokens += int(usage.get("input_tokens") or 0)
                self.output_tokens += int(usage.get("output_tokens") or 0)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        self.errors += 1

    def as_dict(self) -> dict:
        return {
            "requests": self.requests,
            "errors": self.errors,
            "input_tokens": self.input_tokens if self.usage_complete else None,
            "output_tokens": self.output_tokens if self.usage_complete else None,
        }


@contextmanager
def metered():
    global _HOOK_REGISTERED
    if not _HOOK_REGISTERED:
        register_configure_hook(_METER, inheritable=True)
        _HOOK_REGISTERED = True
    meter = Meter()
    token = _METER.set(meter)
    try:
        yield meter
    finally:
        _METER.reset(token)


# ---------------------------------------------------------------- config


def build_app_config(config: dict, models: list[dict]) -> AppConfig:
    """In-memory AppConfig; ``models`` carry provider settings and stay unrecorded."""
    summarization = config["summarization"]
    return AppConfig.model_validate(
        {
            "models": models,
            "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"},
            "authorization": {"enabled": False},
            "skills": {"deferred_discovery": False},
            "tool_search": {"enabled": False},
            "memory": {"enabled": False},
            "summarization": {
                "enabled": True,
                "model_name": None,
                "trigger": [{"type": kind, "value": value} for kind, value in summarization["trigger"]],
                "keep": {"type": summarization["keep"][0], "value": summarization["keep"][1]},
                "trim_tokens_to_summarize": summarization["trim_tokens_to_summarize"],
            },
        }
    )


def build_middleware(app_config: AppConfig, config: dict) -> DeerFlowSummarizationMiddleware:
    keep = tuple(config["summarization"]["keep"])
    middleware = create_summarization_middleware(
        app_config=app_config,
        keep=keep,
        run_model_name=SUMMARY_MODEL,
        skip_memory_flush=True,
        archive_task_history=False,
        # An empty registry: no operator plugins from a local config.yaml.
        extensions=ExtensionRegistry().build(),
    )
    if middleware is None:
        raise RuntimeError("Summarization middleware could not be built from the benchmark config")
    return middleware


# ---------------------------------------------------------------- compaction


async def compact(middleware: DeerFlowSummarizationMiddleware, messages: list[AnyMessage], *, thread_id: str = "bench") -> dict:
    """Run one forced compaction. A generation failure is a recorded outcome."""
    state = {"messages": list(messages), "summary_text": None}
    runtime = SimpleNamespace(context={"thread_id": thread_id, "user_id": "bench"})
    start = time.perf_counter()
    result, status, error_type = None, "compacted", None
    with metered() as meter:
        try:
            result = await middleware.acompact_state(state, runtime, force=True, raise_on_failure=True)  # type: ignore[arg-type]
            if result is None:
                status = "nothing_to_compact"
        except SummaryGenerationError:
            status = "summary_generation_failed"
        except Exception as exc:  # provider errors may carry endpoint values; keep the type only
            status, error_type = "error", type(exc).__name__
    return {"result": result, "status": status, "error_type": error_type, "seconds": time.perf_counter() - start, "summary_calls": meter.as_dict(), "middleware_passes": middleware.summary_call_count}


def classify(messages: list[AnyMessage], result: Any) -> dict[str, str]:
    """Map every original message ID to summarized, kept, rescued or dropped.

    The retained tail is the suffix after the last summarized message.
    Preserved messages from before that point were rescued (system messages,
    reminders, the current user request). Anything in neither set, such as a
    todo reminder, was dropped.
    """
    position = {message.id: index for index, message in enumerate(messages)}
    summarized = {message.id for message in result.messages_to_summarize}
    preserved = {message.id for message in result.preserved_messages}
    tail_start = max((position[mid] for mid in summarized if mid in position), default=-1) + 1
    classes = {}
    for message in messages:
        if message.id in summarized:
            classes[message.id] = "summarized"
        elif message.id in preserved:
            classes[message.id] = "kept" if position[message.id] >= tail_start else "rescued"
        else:
            classes[message.id] = "dropped"
    return classes


def position_bucket(index: int, total: int) -> str:
    return POSITIONS[min(len(POSITIONS) - 1, index * len(POSITIONS) // max(total, 1))]


# ---------------------------------------------------------------- contexts


def serialize(messages: list[AnyMessage] | tuple[AnyMessage, ...]) -> str:
    """Hermes ``serialize_for_exam`` shape: ``[role] content``, system skipped."""
    parts = []
    for message in messages:
        if message.type == "system":
            continue
        text = message.text
        if text:
            parts.append(f"[{_ROLES.get(message.type, message.type)}] {text}")
    return "\n\n".join(parts)


def raw_summary_block(summary: str) -> str:
    return f"## Conversation summary so far\n{summary}"


def build_contexts(messages: list[AnyMessage], compaction: dict, arms: list[str]) -> dict[str, str]:
    contexts: dict[str, str] = {}
    result = compaction["result"]
    tail = serialize(result.preserved_messages) if result is not None else ""
    for arm in arms:
        if arm == "full":
            contexts[arm] = serialize(messages)
        elif arm == "none":
            contexts[arm] = "(empty)"
        elif result is None:
            continue
        elif arm == "raw":
            contexts[arm] = "\n\n".join(part for part in (raw_summary_block(result.summary_text), tail) if part)
        elif arm == "rendered":
            contexts[arm] = "\n\n".join(part for part in (_render_durable_context_data(result.summary_text, [], []), tail) if part)
    return contexts


def compaction_stats(middleware: DeerFlowSummarizationMiddleware, messages: list[AnyMessage], compaction: dict) -> dict:
    """Metadata only: no summary or message text."""
    result = compaction["result"]
    stats = {key: compaction[key] for key in ("status", "error_type", "seconds", "summary_calls", "middleware_passes")}
    stats["before_tokens"] = middleware.token_counter(messages)
    if result is None:
        return stats
    summary = result.summary_text
    preserved = list(result.preserved_messages)
    after_raw = middleware.token_counter([*preserved, HumanMessage(content=raw_summary_block(summary))])
    after_rendered = middleware.token_counter([*preserved, HumanMessage(content=_render_durable_context_data(summary, [], []))])
    stats.update(
        {
            "trigger_tokens": result.total_tokens,
            "summary_chars": len(summary),
            "summary_render_char_budget": _SUMMARY_RENDER_CHAR_BUDGET,
            "summary_truncated_when_rendered": len(summary) > _SUMMARY_RENDER_CHAR_BUDGET,
            "summarized_messages": len(result.messages_to_summarize),
            "preserved_messages": len(preserved),
            "after_tokens": {"raw": after_raw, "rendered": after_rendered},
            "compression_ratio": {"raw": after_raw / stats["before_tokens"], "rendered": after_rendered / stats["before_tokens"]},
        }
    )
    return stats
