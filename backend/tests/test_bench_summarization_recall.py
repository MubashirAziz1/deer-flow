"""Offline tests for scripts/benchmark/summarization_recall: stub models, no network."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from deerflow.config.memory_config import MemoryConfig
from deerflow.config.task_continuity_config import TaskContinuityConfig
from scripts.benchmark.summarization_recall import harness, policies, runner
from scripts.benchmark.summarization_recall.transcript import load_transcript, planted_questions, synthetic_transcript, to_langchain, write_synthetic

pytestmark = pytest.mark.benchmark

_CODE_LINE = re.compile(r"region (\d+) is (Z\d+)")


class _CodeKeepingSummarizer(BaseChatModel):
    """Summarizer stub: keeps every planted deploy code it sees, records each prompt."""

    prompts: list[str] = []
    fail: bool = False
    forget: bool = False

    @property
    def _llm_type(self) -> str:
        return "code-keeping-summarizer"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.fail:
            raise RuntimeError("summary provider down")
        prompt = "\n".join(str(m.content) for m in messages)
        self.prompts.append(prompt)
        codes = {} if self.forget else dict(_CODE_LINE.findall(prompt))
        text = "\n".join(f"The deploy code for region {r} is {c}." for r, c in sorted(codes.items(), key=lambda kv: int(kv[0]))) or "No codes yet."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class _Cfg(SimpleNamespace):
    def model_copy(self, update):
        return _Cfg(**{**vars(self), **update})


def _app_config() -> _Cfg:
    models = [SimpleNamespace(name="stub-model")]
    return _Cfg(models=models, get_model_config=lambda name: next((m for m in models if m.name == name), None), memory=MemoryConfig(enabled=False), task_continuity=TaskContinuityConfig())


@pytest.fixture
def summarizer(monkeypatch):
    model = _CodeKeepingSummarizer(prompts=[])
    monkeypatch.setattr("deerflow.agents.middlewares.summarization_middleware.create_chat_model", lambda *a, **k: model)
    return model


async def _stub_ask(prompt: str) -> str:
    """Answerer, query writer and judge, keyed on the Hermes prompt shapes."""
    if prompt.startswith("Score this answer"):
        gold = re.search(r"^GOLD: (.*)$", prompt, re.M).group(1)
        answer = re.search(r"^ANSWER: (.*)$", prompt, re.M | re.S).group(1)
        return json.dumps({"score": 2 if gold in answer else 0, "why": "stub"})
    region = re.search(r"QUESTION: What is the deploy code for region (\d+)\?", prompt).group(1)
    if "Write the best search query" in prompt:
        return f"deploy code region {region}"
    found = re.search(rf"region {region} is (Z\d+)", prompt)
    return found.group(1) if found else "NOT IN CONTEXT; unknown"


def test_region_scoping_summarizes_only_the_middle(summarizer):
    """Hermes' tripwire: the summarizer sees the cut-away region, never the kept tail."""
    messages = to_langchain(synthetic_transcript(n_turns=60))
    middleware = policies.build_middleware(_app_config(), policies.POLICIES["tail6"], run_model=None, summary_model=None)
    summarized, preserved, _tokens = harness.plan_partition(middleware, messages, thread_id="t-scope")

    preserved_ids = {m.id for m in preserved}
    assert "m00001" in preserved_ids  # the current (only) user request is rescued
    assert not preserved_ids & {m.id for m in summarized}
    calls_kept = {c["id"] for m in preserved if isinstance(m, AIMessage) for c in m.tool_calls}
    assert all(m.tool_call_id in calls_kept for m in preserved if isinstance(m, ToolMessage))

    assert summarizer.prompts == []  # planning never calls the model


@pytest.mark.asyncio
async def test_compaction_input_excludes_tail(summarizer):
    messages = to_langchain(synthetic_transcript(n_turns=60))
    middleware = policies.build_middleware(_app_config(), policies.POLICIES["tail6"], run_model=None, summary_model=None)
    compaction = await harness.compact(middleware, messages, thread_id="t-tail")

    assert compaction.error is None and compaction.llm_calls >= 1
    summary_input = "\n".join(summarizer.prompts)
    assert "result-0" in summary_input
    assert "result-59" not in summary_input  # last tool round stays verbatim in the tail
    context = harness.render_context(compaction.result)
    assert context.startswith("<durable_context_data>\n## Conversation summary so far")
    assert "region 0 is Z" in context


@pytest.mark.asyncio
async def test_run_writes_scorecard_and_scores_recovery(summarizer, tmp_path):
    settings = runner.RunSettings(out_dir=tmp_path, arms=["default", "tail6+recovery"], synthetic_turns=60, also_uncompacted=True, concurrency=2)
    card = await runner.run(_app_config(), settings, ask=_stub_ask, now=lambda: "fixed")

    by_arm = {row["arm"]: row for row in card}
    assert set(by_arm) == {"uncompacted_control", "default", "tail6+recovery"}
    for row in card:
        assert row["recall_pct"] == 100.0, row
    assert by_arm["default"]["summary_llm_calls"] >= 1
    assert by_arm["default"]["after_tokens"] < by_arm["default"]["before_tokens"]

    details = json.loads((tmp_path / "details" / "tail6_recovery_r0.json").read_text(encoding="utf-8"))
    assert all(r["search_query"].startswith("deploy code region") for r in details["results"])
    metadata = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["questions"] == {"count": 6, "sha256": metadata["questions"]["sha256"], "source": "planted"}
    assert set(metadata["policies"]) == {"default", "tail6"}
    assert metadata["transcript"]["synthetic_turns"] == 60 and metadata["transcript"]["synthetic_seed"] == 7
    assert (tmp_path / "scorecard.json").exists()
    saved = json.loads((tmp_path / "synthetic_transcript.json").read_text(encoding="utf-8"))
    assert saved["messages"] == synthetic_transcript(n_turns=60)


@pytest.mark.asyncio
async def test_exported_synthetic_round_trips_with_planted_questions(summarizer, tmp_path):
    """``synthetic`` writes a file; passing it back with --transcript gives the same run, no LLM questions."""
    info = write_synthetic(tmp_path / "fixture.json", turns=60, seed=11)
    assert info["planted_facts"] == 6
    assert json.loads((tmp_path / "fixture.questions.json").read_text(encoding="utf-8")) == planted_questions(synthetic_transcript(n_turns=60, seed=11))

    async def no_question_generation(prompt: str) -> str:
        assert not prompt.startswith("You are building a factual recall exam")
        return await _stub_ask(prompt)

    settings = runner.RunSettings(out_dir=tmp_path / "run", arms=["default"], transcript=tmp_path / "fixture.json")
    card = await runner.run(_app_config(), settings, ask=no_question_generation, now=lambda: "fixed")

    assert card[0]["recall_pct"] == 100.0
    metadata = json.loads((tmp_path / "run" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["questions"]["source"] == "planted" and metadata["transcript"]["synthetic"] is False
    assert not (tmp_path / "run" / "synthetic_transcript.json").exists()


@pytest.mark.asyncio
async def test_lossy_summary_lowers_recall_and_recovery_restores_it(summarizer, tmp_path):
    summarizer.forget = True
    card = await runner.run(_app_config(), runner.RunSettings(out_dir=tmp_path, arms=["default", "default+recovery"], synthetic_turns=60), ask=_stub_ask, now=lambda: "fixed")

    by_arm = {row["arm"]: row for row in card}
    # Only region 5's code sits in the kept tail; the other five were summarized away.
    assert by_arm["default"]["recall_pct"] == pytest.approx(100 / 6, abs=0.1)
    assert by_arm["default"]["recall_pct_gold_not_in_context"] == 0.0
    # Hermes' search drops terms under 3 characters, so "region 3" cannot pick
    # its row out of five lookalike facts and top_k=4 misses one: kept as in Hermes.
    assert by_arm["default+recovery"]["recall_pct"] > 50.0


@pytest.mark.asyncio
async def test_summary_failure_is_recorded_not_scored(summarizer, tmp_path):
    summarizer.fail = True
    card = await runner.run(_app_config(), runner.RunSettings(out_dir=tmp_path, arms=["default"], synthetic_turns=60), ask=_stub_ask, now=lambda: "fixed")

    assert card[0]["recall_pct"] is None
    assert card[0]["error"].startswith("summary_generation_failed")


def test_plan_warns_when_over_the_step_cap(summarizer, monkeypatch):
    monkeypatch.setitem(policies.POLICIES, "tiny", {"keep": ("messages", 4), "trim_tokens_to_summarize": 50})
    rows = runner.plan(_app_config(), runner.RunSettings(out_dir=None, arms=["tiny", "trim16k"], synthetic_turns=60))

    assert "warning" in rows[0]
    assert "warning" not in rows[1] and rows[1]["summarized"] > 0


def test_keyword_search_finds_archived_fact():
    archive = harness.archive_rows(SimpleNamespace(messages_to_summarize=(HumanMessage(content="The deploy code for region 3 is Z4242.", id="h1"), AIMessage(content="unrelated filler text here", id="a1"))))
    assert "Z4242" in harness.keyword_search(archive, "deploy code region 3")
    assert harness.keyword_search(archive, "zz") == "(no results)"


def test_load_transcript_cap_drops_dangling_tool_calls(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"messages": synthetic_transcript(n_turns=40)}), encoding="utf-8")
    capped = load_transcript(path, cap_tokens=3000)
    assert capped and not capped[-1].get("tool_calls")
    assert len(capped) < 83
