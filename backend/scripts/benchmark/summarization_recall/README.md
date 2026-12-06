# Summarization recall eval

Measures what `DeerFlowSummarizationMiddleware` costs in recall, not only in
tokens. It follows `hermes-agent/evals/compaction/` step for step, so the two
scorecards can be read side by side:

1. Load a long transcript (Hermes shape: `{"messages": [...]}` of OpenAI-style
   chat dicts) and keep a chronological prefix up to `--cap-tokens`.
2. Questions: a transcript with planted deploy codes (the synthetic fixture)
   uses them; any other transcript gets LLM-written questions from the region
   the `--question-policy` summarizes (cached in the run directory).
3. For each arm, build a fresh middleware with the production factory
   `create_summarization_middleware` and run `acompact_state(force=True)`.
4. Answer each question from the compacted context only, then judge against
   gold with Hermes' 2/1/0 judge. The answerer never sees gold.
5. Write the scorecard.

The question, answer, judge and search-query prompts and the FTS5 search
simulation are Hermes' text unchanged; only "session_search" reads
"history_search".

## Start with the synthetic transcript

Test the system on the synthetic fixture before spending tokens on a real
transcript. Every command uses it when `--transcript` is omitted. The fixture
is the Hermes smoke transcript: an opening user request, then tool rounds of
about 600 tokens each, with a deploy code planted every 10th turn. Its
questions come from the planted codes, so no LLM writes them and the gold
answers are exact.

```bash
# 1. Write the fixture and its questions to inspect them (no config or model needed)
uv run python -m scripts.benchmark.summarization_recall synthetic \
    --out scripts/benchmark/summarization_recall/runs/synthetic/fixture.json --synthetic-turns 200 --synthetic-seed 7

# 2. Dry run: partition every arm without model calls; warns before the 64-step cap
uv run python -m scripts.benchmark.summarization_recall plan --synthetic-turns 200

# 3. A small, cheap first run (60 turns, 6 facts), then the full 200-turn one
uv run python -m scripts.benchmark.summarization_recall run --synthetic-turns 60 \
    --arms default,default+recovery --out scripts/benchmark/summarization_recall/runs/smoke
uv run python -m scripts.benchmark.summarization_recall run --also-uncompacted \
    --out scripts/benchmark/summarization_recall/runs/synthetic-200
```

A run on the fixture saves the transcript it used as
`synthetic_transcript.json`. Passing that file, or one written by `synthetic`,
back with `--transcript` reproduces the run: any transcript that carries
planted deploy codes uses them as its questions. Change `--synthetic-seed` to
get different codes with the same layout.

On a working setup `uncompacted_control` scores 100%. Planted codes that land
in the kept tail are answered word for word, so
`recall_pct_gold_not_in_context` is the number that shows what the summary
kept.

## Run

From `backend/`. Models come from `config.yaml` by name, so credentials
resolve the way the Gateway resolves them.

```bash
# Dry run: partition every arm, no model calls. Warns when an arm will hit the 64-step cap.
uv run python -m scripts.benchmark.summarization_recall plan

# Real transcript, chosen arms and models
uv run python -m scripts.benchmark.summarization_recall run \
    --transcript /path/lineage.json --cap-tokens 500000 \
    --arms default+recovery,trim16k+recovery,tail25k+recovery \
    --run-model <name> --summary-model <name> --eval-model <name> \
    --questions 15 --out scripts/benchmark/summarization_recall/runs/run2

uv run python -m scripts.benchmark.summarization_recall report scripts/benchmark/summarization_recall/runs/run2
```

`--repetitions N` repeats compaction and answering for each arm. Offline
tests: `uv run pytest tests/test_bench_summarization_recall.py -q`.

## Arms

An arm is `<policy>` (closed book) or `<policy>+recovery` (one search
round-trip over the summarized region before answering, as Hermes'
`+recovery`). Policies live in `policies.py`:

| Policy | `keep` | `trim_tokens_to_summarize` | Hermes analogue |
| --- | --- | --- | --- |
| `default` | 20 messages | 4,000 | production defaults |
| `trim16k` | 20 messages | 16,000 | same tail, fewer summary steps |
| `tail25k` | 25,000 tokens | 16,000 | lean mode's 25K tail |
| `tail6` | 6 messages | 16,000 | `codex_style` |
| `unbounded` | 20 messages | `null` | one summary call for the whole region |

`--also-uncompacted` adds `uncompacted_control`, answered from the full
transcript: the recall ceiling.

## What is scored

- **Context.** The summary is not a message in DeerFlow. The scored context is
  `_render_durable_context_data(summary)`, which is escaped and bounded the way
  production shows it, followed by the preserved messages as `[role] content`.
- **`recall_pct`** is the sum of scores divided by 2n, as in Hermes.
  **`recall_pct_gold_not_in_context`** counts only questions whose gold string
  is absent from the scored context, which isolates what the summary lost.
- **Failures.** A `SummaryGenerationError` is recorded in `error` with no
  recall. It is never scored as zero.
- **Cost.** `summary_llm_calls` and `summary_usage` count every summary model
  call, including fallback candidates. `eval_usage.json` holds the harness's
  own question, answer and judge spend. No prices are fetched.

## Differences from Hermes to keep in mind

- **The 64-step cap.** The middleware summarizes in steps of
  `trim_tokens_to_summarize` and gives up after 64 steps. Run `plan` first: at
  the 4,000 default, about 130K tokens of summarized history already needs up
  to 59 steps.
- **No head protection.** DeerFlow keeps system messages and the latest user
  request, not the first exchange. Questions come from the exact summarized
  partition, so this does not bias the question set.
- **Search terms under three characters are dropped** by Hermes' search
  simulation, kept here as is. Questions that differ only by a short number
  ("region 3") can miss with `top_k=4`.
- **Isolation.** Memory flush, task-history archiving and extension observers
  are off, and every arm and repetition uses its own thread id, because a
  step-cap breach starts a five-minute cooldown per thread.

## Outputs

`runs/` is gitignored. Each run directory holds:

- `scorecard.json`, `scorecard.md`: counts and scores only.
- `metadata.json`: protocol, git revision, transcript and question SHA-256,
  policies, model names, prompt hashes.
- `synthetic_transcript.json`: only for a run on the synthetic fixture.
- `questions.json`, `details/*.json`, `eval_usage.json`: questions, gold,
  answers, summaries and judge reasons. These contain transcript text, so keep
  them local.
