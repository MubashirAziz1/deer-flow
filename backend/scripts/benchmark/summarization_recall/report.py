"""Render a scorecard as a terminal table and ``scorecard.md``."""

from __future__ import annotations

import json
from pathlib import Path

HEADERS = ("arm", "rep", "recall", "tokens before", "tokens after", "kept", "summary calls", "sec", "error")


def rows(card: list[dict]) -> list[tuple[str, ...]]:
    out = []
    for s in sorted(card, key=lambda s: -(s.get("recall_pct") if s.get("recall_pct") is not None else -1)):
        before, after = s.get("before_tokens") or 0, s.get("after_tokens")
        kept = f"{100 * after / before:.1f}%" if before and after is not None else "-"
        recall = f"{s['recall_pct']}%" if s.get("recall_pct") is not None else "-"
        out.append(
            (
                s["arm"],
                str(s.get("repetition", 0)),
                recall,
                f"{before:,}",
                f"{after:,}" if after is not None else "-",
                kept,
                str(s.get("summary_llm_calls", "-")),
                str(s.get("compress_seconds", "-")),
                s.get("error") or "",
            )
        )
    return out


def render(out_dir: Path) -> str:
    card = json.loads((out_dir / "scorecard.json").read_text(encoding="utf-8"))
    table = rows(card)
    widths = [max(len(HEADERS[i]), *(len(r[i]) for r in table)) if table else len(HEADERS[i]) for i in range(len(HEADERS))]
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(HEADERS))
    text = [line, "-" * len(line), *("  ".join(r[i].ljust(widths[i]) for i in range(len(HEADERS))) for r in table)]
    md = ["| " + " | ".join(HEADERS) + " |", "|" + "|".join("---" for _ in HEADERS) + "|", *("| " + " | ".join(r) + " |" for r in table)]
    (out_dir / "scorecard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return "\n".join(text)
