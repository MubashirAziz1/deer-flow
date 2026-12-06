"""Policy matrix and production middleware construction.

A Hermes policy is a set of ContextCompressor kwargs. A DeerFlow policy is a
``SummarizationConfig`` override (``keep`` and ``trim_tokens_to_summarize``);
the middleware itself is built by the production factory,
``create_summarization_middleware``, from a copy of the loaded ``AppConfig``.
Add a policy here and the runner picks it up by name.
"""

from __future__ import annotations

from typing import Any

from deerflow.agents.middlewares.summarization_middleware import DeerFlowSummarizationMiddleware, create_summarization_middleware
from deerflow.config.summarization_config import ContextSize, SummarizationConfig
from deerflow.extensions.registry import EMPTY_EXTENSIONS

# ``force=True`` bypasses the trigger; it is set only because the config needs one.
_UNUSED_TRIGGER = ContextSize(type="tokens", value=10_000_000)

POLICIES: dict[str, dict[str, Any]] = {
    # Production defaults: keep 20 messages, 4,000-token summary steps (64-step cap).
    "default": {"keep": ("messages", 20), "trim_tokens_to_summarize": 4000},
    # Same tail, larger steps, so long transcripts stay under the 64-step cap.
    "trim16k": {"keep": ("messages", 20), "trim_tokens_to_summarize": 16000},
    # Token-sized tail, about Hermes lean mode's 25K cap.
    "tail25k": {"keep": ("tokens", 25_000), "trim_tokens_to_summarize": 16000},
    # Codex-style posture: almost no tail, the summary carries everything.
    "tail6": {"keep": ("messages", 6), "trim_tokens_to_summarize": 16000},
    # One unbounded summary step; needs a summary model that fits the whole region.
    "unbounded": {"keep": ("messages", 20), "trim_tokens_to_summarize": None},
}


def policy_app_config(app_config: Any, spec: dict[str, Any], *, summary_model: str | None) -> Any:
    """Copy ``app_config`` with summarization enabled for ``spec``; memory and continuity stay out."""
    keep_type, keep_value = spec["keep"]
    summarization = SummarizationConfig(
        enabled=True,
        model_name=summary_model,
        trigger=_UNUSED_TRIGGER,
        keep=ContextSize(type=keep_type, value=keep_value),
        trim_tokens_to_summarize=spec["trim_tokens_to_summarize"],
        summary_prompt=spec.get("summary_prompt"),
    )
    return app_config.model_copy(update={"summarization": summarization})


def build_middleware(app_config: Any, spec: dict[str, Any], *, run_model: str | None, summary_model: str | None) -> DeerFlowSummarizationMiddleware:
    """Build one fresh middleware per policy and repetition.

    A fresh instance keeps the no-op summary reuse cache from leaking between
    arms. Memory flush, task-history archiving and extension observers are off
    so the eval measures summarization alone and writes nothing outside its
    run directory.
    """
    middleware = create_summarization_middleware(
        app_config=policy_app_config(app_config, spec, summary_model=summary_model),
        keep=spec["keep"],
        skip_memory_flush=True,
        archive_task_history=False,
        run_model_name=run_model,
        extensions=EMPTY_EXTENSIONS,
    )
    if middleware is None:
        raise RuntimeError("create_summarization_middleware returned None: no run model could be built from config.yaml")
    return middleware
