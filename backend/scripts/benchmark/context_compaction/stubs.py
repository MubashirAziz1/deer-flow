"""Deterministic offline chat models for the test and the ``plan`` command.

They are loaded through the production model factory by class path
(``use: scripts.benchmark.context_compaction.stubs:StubSummaryModel``), so the
middleware builds them exactly as it builds a provider model. They read only
the prompt they receive and never touch the network.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_FACT = re.compile(r"deploy code for region (\d+) is (Z\d+)")
_QUESTION = re.compile(r"QUESTION: What is the deploy code for region (\d+)\?")


def _prompt_text(messages: list[BaseMessage]) -> str:
    return "\n".join(message.text for message in messages)


def _result(text: str, prompt: str) -> ChatResult:
    usage = {"input_tokens": len(prompt) // 4, "output_tokens": len(text) // 4, "total_tokens": (len(prompt) + len(text)) // 4}
    return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text, usage_metadata=usage))])


class StubSummaryModel(BaseChatModel):
    """Summarizes by copying planted facts from the existing summary and new source.

    ``keep_regions="even"`` drops odd regions, so a test can see facts lost in
    the summary while the retained tail still answers its own questions.
    """

    model: str = "stub-summary"
    keep_regions: str = "all"
    blank: bool = False

    @property
    def _llm_type(self) -> str:
        return "compaction-bench-stub-summary"

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        prompt = _prompt_text(messages)
        if self.blank:  # production treats a blank summary as a generation failure
            return _result("", prompt)
        facts = {int(region): code for region, code in _FACT.findall(prompt)}
        if self.keep_regions == "even":
            facts = {region: code for region, code in facts.items() if region % 2 == 0}
        lines = ["The agent is working through the checklist."]
        lines += [f"The deploy code for region {region} is {code}." for region, code in sorted(facts.items())]
        return _result("\n".join(lines), prompt)


class StubAnswerModel(BaseChatModel):
    """Answers deploy-code questions from the context alone; judges with a fixed score."""

    model: str = "stub-answer"
    judge_score: int = 0

    @property
    def _llm_type(self) -> str:
        return "compaction-bench-stub-answer"

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        prompt = _prompt_text(messages)
        if prompt.startswith("Score this answer"):
            return _result(json.dumps({"score": self.judge_score, "why": "stub judge"}), prompt)
        question = _QUESTION.search(prompt)
        context = prompt.split("\nQUESTION:", 1)[0]
        if question:
            codes = {region: code for region, code in _FACT.findall(context)}
            code = codes.get(question.group(1))
            if code:
                return _result(f"The deploy code for region {question.group(1)} is {code}.", prompt)
        return _result("NOT IN CONTEXT; no guess", prompt)
