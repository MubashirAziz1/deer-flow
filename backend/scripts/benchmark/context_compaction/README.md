# Context-compaction recall benchmark

Measures how many facts survive when DeerFlow's summarization middleware
compacts a long conversation. It mirrors the Hermes compaction eval
(`hermes-agent/evals/compaction/`): plant facts, compact, ask a fresh
tool-less model questions with only the compacted context, and grade against
gold. The answer and judge prompts are copied verbatim from Hermes.

It calls the production middleware directly:
`create_summarization_middleware(app_config, keep, run_model_name, skip_memory_flush=True, archive_task_history=False)`
and then `acompact_state(state, runtime, force=True, raise_on_failure=True)`.
It does not use the Gateway, an agent run, `compact_thread_context` or a
checkpointer. The middleware receives an empty extension registry, so local
`config.yaml` plugins are not loaded.

## Run

From `backend/`, with an OpenAI-compatible Chat Completions endpoint:

```bash
export COMPACTION_BENCH_BASE_URL="https://provider.example/v1"
export COMPACTION_BENCH_SUMMARY_MODEL="your-summary-model"
# Optional: COMPACTION_BENCH_API_KEY, COMPACTION_BENCH_ANSWER_MODEL and
# COMPACTION_BENCH_JUDGE_MODEL (each defaults to the previous model).
uv run python -m scripts.benchmark.context_compaction run
```

This generates the 200-turn synthetic transcript, writes it into the next
`run_NN/` folder, compacts it, answers every question in every arm and writes
the report. Options:

- `--repetitions N` repeats compaction and answering; repetition `r` uses
  seed `config.seed + r`.
- `--arm raw --arm full` selects arms (default: all four in `config.json`).
- `--judge` sends answers that are not an exact match to the LLM judge.
- `--transcript path.json` uses a Hermes dict transcript or a
  `messages_to_dict` file instead of the synthetic one.
- `--questions path.json` uses a list of `{id, q, gold, source_message_id}`.
- `--config path.json` uses a versioned config variant.

Check the partition offline first, with a stub summarizer and no network:

```bash
uv run python -m scripts.benchmark.context_compaction plan
uv run pytest tests/test_bench_context_compaction.py -q
```

## Arms and grading

| Arm | Context given to the answerer |
| --- | --- |
| `raw` | `## Conversation summary so far` + summary text, then the preserved messages |
| `rendered` | `_render_durable_context_data(summary, [], [])`, then the preserved messages |
| `full` | The uncompacted transcript (recall ceiling) |
| `none` | No context (guessing floor) |

`rendered` reproduces production: the summary is HTML-escaped and bounded to
`_SUMMARY_RENDER_CHAR_BUDGET` (6,000 characters, head and tail kept). The
private function imports cleanly, so the benchmark calls it rather than a
copy. Messages are serialized as `[role] content`, system messages skipped,
as in Hermes.

Each question is classified by where its `source_message_id` went:
`summarized` (in `messages_to_summarize`), `kept` (the retained tail),
`rescued` (preserved although it sat before the cut, such as the current user
request) or `dropped`. Report recall for `summarized` questions: the other
classes are answered from verbatim messages.

Grading is deterministic first: normalized, case-insensitive whole-token
match of gold in the answer scores 2; a match only after `NOT IN CONTEXT`
scores 1; otherwise 0. With `--judge`, answers below 2 get the Hermes 0/1/2
judge, which sees gold; the answerer never does. `recall` is the share scored
2; `score_pct` is sum / (2n). Retention is a compacted arm's recall divided by
`full`. A `SummaryGenerationError` is recorded as a failed compaction and that
repetition has no `raw`/`rendered` rows; it is never scored as zero recall.

## Outputs

Each run folder (ignored by `.gitignore`) holds:

- `synthetic_transcript.json`, `langchain_messages.json`, `questions.json`:
  inputs, including gold.
- `results.json`: metadata, report and per-question rows with IDs, classes,
  positions and scores only. This is the file that may be published.
- `details.json`: summaries, questions, gold, answers and judge reasons.
  Keep it local.

`results.json` records the config and its SHA-256, the effective
summarization policy, model IDs, prompt hashes, transcript and questions
SHA-256, benchmark and production source hashes, package versions and git
revision. Per repetition it records summary characters, tokens before and
after, compression ratio, summary model requests and token usage, middleware
passes, wall time and the context size of each arm. Endpoint values and keys
are read only from the environment and are never written.

## Synthetic transcript and defaults

`config.json` uses `SummarizationConfig` defaults for `keep` (20 messages)
and `trim_tokens_to_summarize` (4,000), and the `config.example.yaml` trigger
(32,000 tokens; `force=True` bypasses it, `plan` reports whether it would
fire). On the 200-turn transcript (403 messages, 20 planted facts, about 128K
tokens) the cut keeps 21 messages, because the pair rule pulls the AI message
of turn 190 into the tail. 19 facts are summarized, 1 is kept and none are
rescued; the first user message and the system message are rescued.

With the 4,000-token budget the stub summarizer needs 32 chunk calls. A real
summary carries up to half the budget into each step, so a real run can need
about 62 calls, close to the 64-chunk cap. A cap breach is recorded as a
failed compaction; raise `trim_tokens_to_summarize` in a config variant if
that happens. Each repetition uses its own thread ID because a breach starts
a five-minute cooldown per thread.

The `full` arm sends about 491K characters (about 123K tokens) per question.
With 20 questions this dominates the cost; drop it with `--arm` after one
baseline run.
