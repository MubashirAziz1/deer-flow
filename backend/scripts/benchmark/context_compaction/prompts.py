"""Answer and judge prompts, copied verbatim from the Hermes compaction eval.

Source: hermes-agent ``evals/compaction/runner.py`` (``ANSWER_PROMPT`` and
``JUDGE_PROMPT``). Keep them identical so scores stay comparable; a change is
a new protocol version in ``config.json``.
"""

ANSWER_PROMPT = """You are an AI agent resuming a work session. Below is your CURRENT conversation context (it may include a compaction summary of earlier work). Answer the question using ONLY this context. If the context does not contain the answer, say exactly "NOT IN CONTEXT" and give your best guess after a semicolon.

CONTEXT:
{context}

QUESTION: {question}

Answer in one or two sentences."""  # noqa: E501

JUDGE_PROMPT = """Score this answer against the gold answer. Reply with STRICT JSON: {{"score": 2|1|0, "why": "..."}}.
2 = factually matches gold (wording may differ)
1 = partially correct or hedged-but-right ("NOT IN CONTEXT; guess X" where X is right scores 1)
0 = wrong, or "NOT IN CONTEXT" with a wrong/no guess

QUESTION: {question}
GOLD: {gold}
ANSWER: {answer}"""

PROMPTS = {"answer": ANSWER_PROMPT, "judge": JUDGE_PROMPT}
