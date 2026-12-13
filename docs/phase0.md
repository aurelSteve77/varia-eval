# Phase 0 report

December 13, 2026. Phase 0 of the [Varia specification](https://github.com/aurelSteve77/varia-common/blob/main/docs/SPEC.md):
foundations, real data, generator v0, end-to-end agent, first numbers.

## What runs end to end

```text
varia-ingest fetch      ->  DuckDB warehouse of public data (14 views)
varia-env generate      ->  validated tasks, one DuckDB warehouse + graphs.json each
varia-eval run          ->  heuristic baseline, or a model through varia-harness
varia-harness           ->  LangGraph agent, 6 tools, scored episodes
```

## Data

| Source | Rows used | Notes |
| --- | --- | --- |
| Olist (Kaggle) | 112,101 order lines, 2016-2018 | 5 Brazilian macro-regions × top 10 categories + other |
| Online Retail II (UCI) | 1,041,669 invoice lines, 2009-2011 | 5 countries + other × 7 keyword product families + other |
| ECB reference rates | 27,660 daily rates, 6 currencies | for FX causes (phase 1) |
| Public holidays | 1,060 days, 5 countries | for seasonality causes (phase 1) |

SEC EDGAR returned 403 from the build environment; it is a phase 1 source anyway.

## Benchmark v0

100 tasks in "real + perturbation" mode, level 1 (10 tables, clear names, one cause).

| Dataset | Tasks | Months | Seeds tried | Acceptance | Median abs. variance |
| --- | --- | --- | --- | --- | --- |
| Olist | 60 | May-Aug 2018 | 98 | 61% | 1.8% |
| Online Retail II | 40 | Jun-Oct 2011 | 48 | 83% | 2.5% |

Rejected draws are causes that would not stand out from the budget noise (identifiability
check). Cause mix: price 29, volume 31, duplicating join 12, unit change 12, controls 16.

**Budget choice.** A seasonal-naive budget (same month last year, growth-adjusted) was measured
first on Olist: it leaves a global variance of −17% to −60% because of the marketplace's 2017
growth, which would drown any planted cause. v0 therefore uses each segment's actuals within ±2%
as the budget; the seasonal-naive budget stays available for harder levels.

## Heuristic baseline

Price / volume decomposition per segment, then the largest effect above 1% of the budget.

| Cause | Olist n | Olist cause accuracy | Online Retail n | Online Retail cause accuracy |
| --- | --- | --- | --- | --- |
| Price | 13 | 1.00 | 16 | 1.00 |
| Volume | 18 | 1.00 | 13 | 1.00 |
| Duplicating join | 9 | 0.00 | 3 | 0.00 |
| Unit change | 8 | 0.00 | 4 | 0.00 |
| Control | 12 | 1.00 | 4 | 1.00 |
| **All** | **60** | **0.72** (reward 0.73) | **40** | **0.83** (reward 0.81) |

The heuristic solves every business and control task and fails every data task, which it cannot
see by construction. **Finding**: level-1 business tasks are too easy, as the spec's first risk
predicted. Phase 1 must add what a decomposition cannot handle: distractors, two simultaneous
causes, mix effects, FX and seasonality causes, and the seasonal-naive budget.

## Qwen3.5-2B through the harness (smoke test)

Base model, no training, served on CPU with `varia-harness serve-local` (transformers, bf16),
tool budget 12, on 5 Olist tasks (one per cause type). One turn takes about 40 s with a
1,300-token prompt; an episode takes about 20 minutes on 2 CPU cores, because Qwen3.5's linear
attention falls back to a reference PyTorch implementation on CPU.

Two episodes completed before the run was stopped (about 20 minutes each on CPU):

| Task | Gold | Tool calls | Outcome | Reward |
| --- | --- | --- | --- | --- |
| olist-201808-000000 | control (nothing abnormal) | 16 | Submitted `data` on `raw_sales`: it read a count over three different order ids as duplicates. False alarm, budget exceeded. | −0.20 |
| olist-201805-000002 | duplicating join in fct_sales, Southeast / watches_gifts | 18 | Never joined budget and actuals in one query (5 SQL errors in a row), spent its budget, then submitted `business` without a cause: invalid answer. | −0.20 |

What this shows:

- **The chain works end to end**: LangGraph → OpenAI API → Qwen3.5 XML tool calls → in-process
  tools → forced final answer → scored episode.
- **The base model is far from the task**, which is the expected starting point for SFT and RL:
  it explores sensibly (tables, driver graph, lineage), but fails at multi-table SQL, ignores the
  tool budget, raises false alarms and produces invalid final answers. The reward correctly gives
  these episodes the format penalty.
- The three remaining smoke tasks (volume, price, unit change) can be resumed with the same
  command; on a GPU with vLLM an episode should take seconds rather than minutes.

```bash
uv run varia-eval run bench/olist/smoke5.jsonl --agent Qwen/Qwen3.5-2B \
    --base-url http://127.0.0.1:8000/v1 --tool-budget 12 --out runs/qwen35-2b-smoke
```

Full traces: [traces/qwen35-2b-smoke-episodes.jsonl](traces/qwen35-2b-smoke-episodes.jsonl).

## Bugs found by running a real model

| Symptom | Cause | Fix |
| --- | --- | --- |
| Tool schemas crashed on `bind_tools` | no-argument tools used `BaseModel` as schema | dedicated empty schema, test converting every tool |
| Completions ran to `max_tokens` with invented tool calls | `<\|im_end\|>` was not a stop token | stop on end of turn |
| Malformed tool calls read as plain text, episode ended without an answer | the model drops closing tags | lenient block-based parser |
| "connection is busy" on parallel tool calls | one DuckDB connection shared by concurrent calls | per-episode lock |
| Episodes ended without an answer | the model kept calling tools after the budget ran out, until the recursion limit | state streamed, then one forced call with only `submit` bound |
| Generator not reproducible | `group_by` order is not deterministic | segments sorted |
| Export failed in CI-like runs | `pyarrow` missing in varia-env and varia-eval | dependency added |

## Still open in phase 0 (need credentials)

- Create the empty varia-bench dataset on the Hub (Hugging Face token).
- Run a frontier model on 5 tasks through the harness (API key).
- 5-minute HF Jobs test with vLLM and Qwen3.5-2B (token and credits); vLLM should use the
  `qwen3_coder` tool-call parser for Qwen3.5's XML format.

## Next: phase 1

Calibrated causes from real data (FX from ECB rates, shifted Easter from real calendars, mix
effects), distractors and multiple causes, SEC EDGAR and OFGL ingestion, BIRD / Spider 2.0
schema skeletons, varia-bench v0.1 on the Hub, start of varia-real labelling.
