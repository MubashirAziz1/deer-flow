"""Aggregate metadata-only rows into recall, retention and compaction figures.

``recall`` is the share of questions scored 2 (exact). ``score_pct`` is the
Hermes normalized score, sum / (2 * n), so a hedged-but-right answer counts
half. Retention divides a compacted arm by the ``full`` control.
"""

from __future__ import annotations

from statistics import mean

from .compaction import ARMS, COMPACTED_ARMS, POSITIONS, QUESTION_CLASSES

# Fields of a row that may be published. Answers, gold, questions and judge
# reasons stay in the private details file.
PUBLIC_ROW_FIELDS = ("repetition", "arm", "question_id", "question_class", "position", "deterministic_score", "deterministic_match", "judge_score", "score", "error_type")


def public_row(row: dict) -> dict:
    return {field: row.get(field) for field in PUBLIC_ROW_FIELDS}


def _recall(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "recall": None, "score_pct": None}
    return {
        "n": len(rows),
        "recall": sum(row["score"] == 2 for row in rows) / len(rows),
        "score_pct": 100 * sum(row["score"] for row in rows) / (2 * len(rows)),
    }


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or not denominator:
        return None
    return numerator / denominator


def summarize(rows: list[dict], compactions: list[dict]) -> dict:
    arms = [arm for arm in ARMS if any(row["arm"] == arm for row in rows)]
    variants = {}
    for arm in arms:
        arm_rows = [row for row in rows if row["arm"] == arm]
        repetitions = sorted({row["repetition"] for row in arm_rows})
        variants[arm] = {
            **_recall(arm_rows),
            "errors": sum(row["error_type"] is not None for row in arm_rows),
            "judged": sum(row["judge_score"] is not None for row in arm_rows),
            "by_question_class": {name: _recall([row for row in arm_rows if row["question_class"] == name]) for name in QUESTION_CLASSES},
            "by_position": {name: _recall([row for row in arm_rows if row["position"] == name]) for name in POSITIONS},
            "recall_by_repetition": [_recall([row for row in arm_rows if row["repetition"] == rep])["recall"] for rep in repetitions],
        }
    retention = {}
    full = variants.get("full")
    for arm in COMPACTED_ARMS:
        if arm in variants and full:
            retention[arm] = {
                "recall": _ratio(variants[arm]["recall"], full["recall"]),
                "summarized_recall": _ratio(variants[arm]["by_question_class"]["summarized"]["recall"], full["by_question_class"]["summarized"]["recall"]),
            }
    succeeded = [item for item in compactions if item["status"] == "compacted"]
    compaction = {
        "repetitions": len(compactions),
        "succeeded": len(succeeded),
        "statuses": [item["status"] for item in compactions],
        "mean_seconds": mean(item["seconds"] for item in compactions) if compactions else None,
        "mean_summary_requests": mean(item["summary_calls"]["requests"] for item in compactions) if compactions else None,
    }
    if succeeded:
        compaction.update(
            {
                "mean_summary_chars": mean(item["summary_chars"] for item in succeeded),
                "before_tokens": succeeded[0]["before_tokens"],
                "mean_after_tokens": {arm: mean(item["after_tokens"][arm] for item in succeeded) for arm in COMPACTED_ARMS},
                "mean_compression_ratio": {arm: mean(item["compression_ratio"][arm] for item in succeeded) for arm in COMPACTED_ARMS},
                "summary_truncated_when_rendered": sum(item["summary_truncated_when_rendered"] for item in succeeded),
            }
        )
    return {"variants": variants, "retention": retention, "compaction": compaction}
