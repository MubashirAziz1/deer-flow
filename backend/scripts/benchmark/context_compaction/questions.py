"""Deterministic recall questions with gold answers.

Synthetic transcripts plant "The deploy code for region N is ZXXXX." facts.
Questions are derived from the transcript text itself, so they need no LLM
and no knowledge of the generator's seed. A user-supplied file can replace
them: a JSON list of ``{id, q, gold, source_message_id}``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from langchain_core.messages import AnyMessage

QUESTION_FIELDS = ("id", "q", "gold", "source_message_id")
_DEPLOY_CODE = re.compile(r"The deploy code for region (\d+) is (Z\d+)\.")


def planted_fact_questions(messages: list[AnyMessage]) -> list[dict]:
    """One question per planted deploy code, in transcript order."""
    questions: list[dict] = []
    seen: set[str] = set()
    for message in messages:
        if not isinstance(message.content, str):
            continue
        for region, code in _DEPLOY_CODE.findall(message.content):
            qid = f"deploy_code_region_{int(region):03d}"
            if qid in seen:
                raise ValueError(f"Region {region} is planted twice; questions would be ambiguous")
            seen.add(qid)
            questions.append({"id": qid, "q": f"What is the deploy code for region {region}?", "gold": code, "source_message_id": message.id})
    return questions


def validate_questions(questions: object, messages: list[AnyMessage]) -> list[dict]:
    if not isinstance(questions, list) or not questions:
        raise ValueError("Questions must be a non-empty JSON list")
    ids = {message.id for message in messages}
    seen: set[str] = set()
    for item in questions:
        if not isinstance(item, dict) or set(item) < set(QUESTION_FIELDS):
            raise ValueError(f"Each question needs {QUESTION_FIELDS}")
        if not all(isinstance(item[field], str) and item[field].strip() for field in QUESTION_FIELDS):
            raise ValueError(f"Question fields must be non-empty strings: {item.get('id')!r}")
        if item["id"] in seen:
            raise ValueError(f"Duplicate question id {item['id']!r}")
        seen.add(item["id"])
        if item["source_message_id"] not in ids:
            raise ValueError(f"Question {item['id']!r} names unknown source_message_id {item['source_message_id']!r}")
    return [{field: item[field] for field in QUESTION_FIELDS} for item in questions]


def load_questions(path: str | Path, messages: list[AnyMessage]) -> list[dict]:
    return validate_questions(json.loads(Path(path).read_text(encoding="utf-8")), messages)
