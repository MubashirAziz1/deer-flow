"""Deterministic grading first, with an optional LLM judge for non-exact answers.

Scores use the Hermes 2/1/0 rubric. The deterministic grader gives 2 when the
normalized gold appears in the answer, 1 when it appears only as a guess after
"NOT IN CONTEXT" (hedged-but-right), and 0 otherwise. Only answers that score
below 2 go to the judge, which sees gold; the answerer never does.
"""

from __future__ import annotations

import json
import re
import unicodedata

NOT_IN_CONTEXT = "not in context"


def normalize(text: str) -> str:
    """Case-folded, NFKC, punctuation as spaces, collapsed whitespace."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[^\w]+", " ", text)
    return " ".join(text.split())


def contains_gold(answer: str, gold: str) -> bool:
    needle = normalize(gold)
    if not needle:
        return False
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", normalize(answer)) is not None


def deterministic_grade(answer: str | None, gold: str) -> dict:
    if not answer:
        return {"score": 0, "match": "empty"}
    abstained = NOT_IN_CONTEXT in normalize(answer)
    if not contains_gold(answer, gold):
        return {"score": 0, "match": "abstained" if abstained else "miss"}
    if abstained:
        return {"score": 1, "match": "hedged"}
    return {"score": 2, "match": "exact"}


def parse_judge(raw: str) -> dict:
    """Parse ``{"score": 0|1|2, "why": ...}``; malformed output scores 0."""
    text = raw or ""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    try:
        verdict = json.loads(text[start:]) if start >= 0 else None
    except json.JSONDecodeError:
        end = text.rfind("}")
        try:
            verdict = json.loads(text[start : end + 1]) if 0 <= start < end else None
        except json.JSONDecodeError:
            verdict = None
    score = verdict.get("score") if isinstance(verdict, dict) else None
    if type(score) is not int or score not in (0, 1, 2):
        return {"score": 0, "parse_error": True, "why": None}
    why = verdict.get("why")
    return {"score": score, "parse_error": False, "why": why if isinstance(why, str) else None}
