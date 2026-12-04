"""Offline contracts for the context-compaction recall benchmark.

The summarizer, answerer and judge are stub chat models loaded through the
production model factory; nothing here needs a network or credentials.
"""

import asyncio
import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, messages_from_dict, messages_to_dict

from scripts.benchmark.context_compaction.grading import contains_gold, deterministic_grade, parse_judge
from scripts.benchmark.context_compaction.questions import planted_fact_questions, validate_questions
from scripts.benchmark.context_compaction.report import PUBLIC_ROW_FIELDS
from scripts.benchmark.context_compaction.runner import DEFAULT_CONFIG, _runtime_env, load_config, run_benchmark, stub_model_entries, write_results
from scripts.benchmark.context_compaction.synthetic_transcript import synthetic_transcript
from scripts.benchmark.context_compaction.to_langchain_messages import dump_langchain_messages, load_transcript_messages, to_langchain_messages

pytestmark = pytest.mark.benchmark

ARMS = ["raw", "rendered", "full", "none"]


def _messages(turns: int = 60):
    return to_langchain_messages(synthetic_transcript(n_turns=turns))


def _run(tmp_path: Path, messages, questions, **entries):
    config = load_config(DEFAULT_CONFIG)
    with _runtime_env(tmp_path):
        return asyncio.run(run_benchmark(messages=messages, questions=questions, config=config, model_entries=stub_model_entries(**entries), arms=ARMS, judge=True))


def test_conversion_assigns_stable_ids_and_round_trips(tmp_path):
    raw = synthetic_transcript(n_turns=3)
    messages = to_langchain_messages(raw)

    assert [type(m) for m in messages[:4]] == [SystemMessage, HumanMessage, AIMessage, ToolMessage]
    assert [m.id for m in messages] == [f"m{i:04d}" for i in range(len(raw))]
    assert messages[2].tool_calls == [{"name": "terminal", "args": {"command": "echo step 0"}, "id": "c0", "type": "tool_call"}]
    assert messages[3].tool_call_id == "c0"

    path = dump_langchain_messages(messages, tmp_path / "langchain_messages.json")
    assert messages_from_dict(json.loads(path.read_text(encoding="utf-8"))) == messages
    assert load_transcript_messages(path) == messages
    (tmp_path / "dict.json").write_text(json.dumps({"messages": raw}), encoding="utf-8")
    assert load_transcript_messages(tmp_path / "dict.json") == messages
    unnamed = messages_to_dict([HumanMessage(content="hi")])
    (tmp_path / "unnamed.json").write_text(json.dumps(unnamed), encoding="utf-8")
    assert load_transcript_messages(tmp_path / "unnamed.json")[0].id == "m0000"


def test_planted_questions_and_user_file_validation():
    messages = _messages(200)
    questions = planted_fact_questions(messages)

    assert len(messages) == 403 and len(questions) == 20
    first = questions[0]
    assert first["q"] == "What is the deploy code for region 0?"
    assert first["source_message_id"] == "m0002" and first["gold"] in messages[2].content
    assert validate_questions(questions, messages) == questions
    with pytest.raises(ValueError, match="unknown source_message_id"):
        validate_questions([{**first, "source_message_id": "m9999"}], messages)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_questions([first, first], messages)


def test_grading_rules():
    assert contains_gold("The code is z6305.", "Z6305")
    assert not contains_gold("The code is Z63051.", "Z6305")
    assert deterministic_grade("Region 0 uses Z6305.", "Z6305") == {"score": 2, "match": "exact"}
    assert deterministic_grade("NOT IN CONTEXT; guess Z6305", "Z6305") == {"score": 1, "match": "hedged"}
    assert deterministic_grade("NOT IN CONTEXT", "Z6305") == {"score": 0, "match": "abstained"}
    assert deterministic_grade(None, "Z6305")["score"] == 0
    assert parse_judge('```json\n{"score": 1, "why": "partial"}\n```') == {"score": 1, "parse_error": False, "why": "partial"}
    assert parse_judge('{"score": true}')["parse_error"] is True
    assert parse_judge("no json")["score"] == 0


def test_offline_flow_classifies_grades_and_reports(tmp_path):
    messages = _messages(60)
    questions = planted_fact_questions(messages)
    questions.append({"id": "user_request", "q": "What did the user ask for?", "gold": "remember the codes", "source_message_id": "m0001"})
    # The summarizer keeps only even regions; regions 1 and 3 are lost.
    outcome = _run(tmp_path, messages, questions, keep_regions="even", judge_score=0)

    [stats] = outcome["compactions"]
    assert stats["status"] == "compacted" and stats["summary_calls"]["requests"] >= 1
    assert stats["question_classes"] == {"summarized": 5, "kept": 1, "rescued": 1}
    assert stats["after_tokens"]["raw"] < stats["before_tokens"]
    rows = {(row["arm"], row["question_id"]): row for row in outcome["rows"]}
    assert rows[("raw", "deploy_code_region_005")]["question_class"] == "kept"
    assert rows[("raw", "user_request")]["question_class"] == "rescued"
    for arm in ("raw", "rendered"):
        assert rows[(arm, "deploy_code_region_002")]["score"] == 2
        assert rows[(arm, "deploy_code_region_003")]["score"] == 0
        assert rows[(arm, "deploy_code_region_003")]["judge_score"] == 0
    assert rows[("full", "deploy_code_region_003")]["score"] == 2
    assert rows[("full", "deploy_code_region_003")]["judge_score"] is None  # exact answers skip the judge
    assert rows[("none", "deploy_code_region_000")]["deterministic_match"] == "abstained"

    results = write_results(tmp_path, outcome, {"protocol": "test"})
    report = results["report"]
    assert report["variants"]["full"]["by_question_class"]["summarized"]["recall"] == 1
    assert report["variants"]["raw"]["by_question_class"]["summarized"]["recall"] == pytest.approx(3 / 5)
    assert report["variants"]["none"]["recall"] == 0
    assert report["retention"]["raw"]["summarized_recall"] == pytest.approx(3 / 5)
    assert set(report["variants"]["raw"]["by_position"]) == {"early", "middle", "late"}
    assert report["compaction"]["succeeded"] == 1

    public = (tmp_path / "results.json").read_text(encoding="utf-8")
    assert all(set(row) == set(PUBLIC_ROW_FIELDS) for row in json.loads(public)["rows"])
    for private in [q["gold"] for q in questions] + ["deploy code for region", "NOT IN CONTEXT"]:
        assert private not in public
    details = json.loads((tmp_path / "details.json").read_text(encoding="utf-8"))
    assert details["summaries"][0].startswith("The agent is working")


def test_summary_failure_is_recorded_not_scored(tmp_path):
    messages = _messages(30)
    outcome = _run(tmp_path, messages, planted_fact_questions(messages), blank_summary=True)

    [stats] = outcome["compactions"]
    assert stats["status"] == "summary_generation_failed"
    assert {row["arm"] for row in outcome["rows"]} == {"full", "none"}
    report = write_results(tmp_path, outcome, {})["report"]
    assert report["compaction"]["succeeded"] == 0
    assert "raw" not in report["variants"] and report["retention"] == {}
