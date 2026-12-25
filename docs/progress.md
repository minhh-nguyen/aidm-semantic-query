# Project progress (catch-up)

Updated: 2026-12-25 (commit `02e2af2`). This document is compiled from the current code, `git log`,
`examples/RESPONSE.md` (baseline run on 2026-12-21/22), `examples/bench/p1.md`, `examples/bench/p2.md`
(parallel + classify-join latency run on 2026-12-25), and `pytest`. Confidence labels:

- **[code]** read directly in the code or tests and reproducible (123 offline tests pass).
- **[run]** a number measured in a real run, taken from `examples/` or from a sub chat.
- **[estimate]** computed, not run.

See also: [features.md](features.md) (features) and [edge-cases.md](edge-cases.md) (if situation X happens, the system does Y).

## 1. Requirements and status of the 9 handout queries

The requirement list is `docs/SemBench Queries.pdf`. All 9 handout queries now have working plans in
`benchmark/`. Latency/cost numbers marked "p2" come from `examples/bench/p2.md` (2026-12-25, empty cache,
parallel execution); Animals numbers come from `examples/RESPONSE.md` (2026-12-21/22). At temperature 1 the
model is not deterministic, so single runs vary.

| Query         | Plan (nodes)                                                                 | Status                                                   | Measured result [run]                                                                                                                                                              |
| ------------- | ---------------------------------------------------------------------------- | -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Movie Q1      | TableScan → SemFilter → Project → Limit(5)                                   | Done                                                     | precision 1.00, recall 1.00; 20 calls, 1.8s, $0.0006 (p2; was 15.4s sequential)                                                                                                    |
| Movie Q3      | TableScan(where `id = 'taken_3'`) → SemFilter → Count                        | Runs, **not yet accurate**                               | predicted 7, gold 14, relative_error 0.50; 120 calls, 7.5s, $0.0031 (p2; was 68.1s sequential)                                                                                     |
| E-Commerce q1 | TableScan → SemFilter → Project(id)                                          | Done on a 20-row sample                                  | precision 1.00, recall 1.00, F1 1.00; 20 calls, 1.1s, $0.0007 (p2; was 11.5s sequential)                                                                                           |
| E-Commerce q3 | TableScan → SemMap → Project(id, category)                                   | Done on a 20-row sample (5 brands × 4 rows)              | ARI 1.00 (2026-12-21); 20 calls, 1.2s, $0.0010 (p2; ARI not captured in p2)                                                                                                        |
| MMQA q1       | DuckDB view (join + `Role='Bob Whitewood'`) → SemMap(director) → Project     | Done                                                     | precision 1.00, recall 1.00; 1 call, 0.9s, $0.00002 (p2; was 8.1s)                                                                                                                 |
| MMQA q2a      | TableScan(images), TableScan(tracks) → Join(classify) → Project(ID, uri)     | Runs with classify Join, **low recall & high variance**  | precision 0.3333, recall 0.4000; 100 calls, 9.8s, $0.0059 (p2; varied 0.0435–0.3333 precision, recall 0.4000 across 3 runs; old pairwise plan: 600 calls, $0.0321, P=0.2273, R=1.0) |
| MMQA q7       | SemFilter(Europe) → DISTINCT Airlines → Join(classify) → Project             | Runs with classify Join, **variance across runs**        | precision 1.0000, recall 1.0000; 200 calls, 18.2s, $0.0096 (p2; earlier run 0.4545/1.0000; old pairwise plan: 2500 calls, $0.1299, P=0.5000, R=1.0)                                 |
| Animals Q1    | TableScan → SemFilter(`{ImagePath:image}`)                                   | Runs for real, 200 images                                | predicted 11, gold 11, relative_error 0.00, **but** 8 TP, 3 FP, 3 FN (precision 0.73, recall 0.73); 200 calls, 148.6s, $0.0163 (2026-12-21)                                        |
| Animals Q10   | TableScan → SemFilter → GroupBy(City, StationID) → OrderBy DESC → Limit(1)   | Done (runs), **wrong result due to Q1 image filter**     | precision 0.00, recall 0.00, f1 0.00; predicted `Mombasa/Station_B` vs gold tie `Eldoret/Station_A` & `Kisumu/Station_A`; 200 calls, 5.5s (cache hits), $0.0163 (2026-12-22)       |

Which queries need images: Animals Q1, Animals Q10, MMQA q2a, MMQA q7. The remaining queries are text-only.

**Animals Q1's count is right for the wrong reason.** Predicted 11 equals gold 11, but the images are
not the same ones. The count-only metric (relative error) hides this, so report precision and recall too.
The mismatches are listed in `logs/animals_q1_mismatches.csv`. That same image-filter error causes
**Animals Q10** to pick the wrong station (2 FNs at the gold stations, 2 FPs at Mombasa stations).

## 2. What was done, in order

1. **Foundation**: `LLMClient` (a single gateway to the API proxy, tracks cost), `config.yaml` (`max_tokens: 1024`), logging, the course helper's cache.
2. **Semantic operators** `sem_filter`, `sem_map` (instruction contains `{column}`; only mentioned columns reach the model, which avoids leaking labels).
3. **Plan nodes** in the Volcano style: `TableScan` (with `where` pushed down to SQL), `SemFilter`, `SemMap`, `Project`, `Limit`, `Count`.
4. **Sequential → parallel `SemFilter`**: sliding window of 20 requests keeping exact row order (see [features.md](features.md)).
5. **Movie Q1/Q3, E-Commerce q1/q3, MMQA q1**: real runs, with the right metric types (precision/recall/F1 for filters, relative error for COUNT, ARI for clustering).
6. **JSON & boolean retries**: `sem_map` and `sem_filter` retry malformed answers up to 5 times (`MAX_RETRIES = 5`); after that `sem_map` writes `None` and `sem_filter` drops the row with a warning log (`b54dc0f`).
7. **Images**: `{column:image}` marker, image check before calling the LLM, downscaling images to at most 960 px, JPEG encoding.
8. **Benchmark infrastructure**: base class `QueryBenchmark` (see [features.md](features.md)); all query scripts live in `benchmark/`.
9. **`GroupBy`, `OrderBy`, and Animals Q10** (`8476356`, `de5de5f`): relational aggregation/sorting nodes implemented and wired up for Animals Q10.
10. **`sem_classify` and classify-based `Join`** (`9553030`, `7bc27ae`, `a109f5a`, `c79771e`): single-label classification over distinct labels in parallel (20 workers), using a none-by-default prompt. Integrated into `mmqa_q2a` and `mmqa_q7`.
11. **Parallel `SemMap`** (`038f525`): `SemMap` now uses the same 20-request sliding window as `SemFilter`.
12. **Mandatory timing & latency baseline** (`81f9f46`, `02e2af2`): `QueryBenchmark.print_footer()` always prints `time=...s` (removed `show_time` toggle); measured latency across 7 benchmarks in `examples/bench/p2.md`.

## 3. Numbers worth remembering (Animals Q1, 200 images, gold = 11 zebra images)

Source: `examples/bench/p1.md` [run].

| Image sent    | Phrasing                                  | TP  | FP  | FN  | Precision | Recall | Total errors |
| ------------- | ----------------------------------------- | --- | --- | --- | --------- | ------ | ------------ |
| original size | v2 "Does this image show a zebra animal?" | 8   | 2   | 3   | 0.80      | 0.73   | 5            |
| 960 px        | v2                                        | 8   | 2   | 3   | 0.80      | 0.73   | 5            |
| original size | v3 "Is there a zebra in this image?"      | 8   | 2   | 3   | 0.80      | 0.73   | 5            |
| 960 px        | v3                                        | 8   | 4   | 3   | 0.67      | 0.73   | 7            |

- Recall is 8/11 in every run: three `IMPALA, ZEBRA` images are always missed. The sub chat remarks that this is a resolution limit (the animal is only about 15–25 px tall); that is the sub chat's remark, not independently confirmed.
- False positives vary between runs (1 to 4 depending on phrasing and run), because the model is not deterministic.
- Throughput on 40 rows, 10 workers: original 0.53 call/s, 960 px 0.82 call/s, 640 px 0.94 call/s (640 px gets 1 more FP).
- Number of workers (from a sub chat, one 40-row measurement): 5 → 0.41; 10 → 0.60; 20 → 0.56 call/s. Nearly saturated at about 10 workers.
- MMQA logo (100 images, no gold): 960 px and original size agree on 100/100, but only 9/100 images are larger than 960 px, so this comparison **proves nothing**.

The evidence on accuracy is thin: 3 phrasings, a 40-row speed sample, one run per condition.

### Movie Q3 experiment: reasoning effort (2026-12-21)

Question: does reasoning effort `none` raise recall compared with the default (effort chosen from the text length)?
Each setting ran 5 times on the 120 `taken_3` reviews (a nonce in the system prompt avoids cache hits).

| Setting | predicted (mean, sd, min–max) | TP mean | FP mean | Cost per run  |
| ------- | ----------------------------- | ------- | ------- | ------------- |
| default | 8.2 (1.30; 7–10)              | 7.2     | 0.6     | about $0.0032 |
| `none`  | 7.2 (1.10; 6–9)               | 6.2     | 0.8     | $0.00141      |

The difference of about 1 review is inside the noise (n = 5). Both settings still miss about half of the 14 positive reviews, so effort is not the lever. `none` is about 55% cheaper.
Published SemBench numbers show the same bias: relative error 0.57 for gemini-2.5-flash in BigQuery, LOTUS and Palimpzest, 0.64 for LOTUS with gpt-4o, and 0.07 for LOTUS with gemini-2.0-flash (see `SemBench/docs/static/data/paper-2025-10-01/movie/metrics/`). Stronger models read "clearly positive" more literally. Scratch scripts: `q3_effort.py` and `q3_repeat.py` in the session scratchpad (outside the repo).

## 4. Open issues (priorities for you)

1. **MMQA q2a recall dropped with single-label `Join`** (recall 0.40, precision 0.04–0.33 across 3 runs in `examples/bench/p2.md`, vs recall 1.00 / precision 0.23 with pairwise filter). One-to-many / overlapping track names cannot be returned when the model may pick only one label. MMQA q7 also shows variance (precision 0.4545 vs 1.0000 at temperature 1).
2. **General `sem_join` and `sem_score` are not implemented.** `Join` in `plan/node.py` is a single-label classification join (only works when one side is a short list of distinct label strings). `sem_ops/sem_join.py` and `sem_ops/sem_score.py` are still stubs.
3. **Animals Q1 / Q10 image filter errors**: 8 TP, 3 FP, 3 FN on `sf_200` cause Q10 to return `Mombasa/Station_B` (F1 = 0.00) instead of the gold tie `Eldoret/Station_A` / `Kisumu/Station_A`.
4. **Movie Q3 recall is low** (6–10 predicted out of 14 across 10 runs): the model is too strict about the words "clearly positive". If you tune the prompt, split the tuning set from the evaluation set to avoid overfitting the 120 rows. Next idea: score 0–10 plus a threshold (`sem_score`), tuned on other movies.
5. **`Limit` on top of parallel `SemFilter` or `SemMap` can exceed its limit**: the sliding window sends 20 requests ahead before the first row is returned, so a small `LIMIT` costs ~20–21 calls (`test_limit_stops_sem_map_early` asserts `21` for `LIMIT 2`).
6. **`GroupBy` only supports `COUNT(*)`** (fixed row count per group); no `SUM`/`AVG`/`COUNT(DISTINCT ...)` yet.
7. **The general engine plumbing is still empty**: `data/loader.py`, `plan/executer.py`, `plan/optimizer.py`, `sql/parser.py`, `sql/to_plan.py` are placeholders, so each benchmark script loads its own data and builds DuckDB views manually.
8. **Cache path mismatch & key churn**: `config.CACHE_DIR` points to `src/aidm_semantic_query/openai_cache/`, while `how_to_use_api_proxy.CACHE_PATH` writes to `src/aidm_semantic_query/utils/openai_cache/`.
9. **The 960 px threshold is a constant** (`IMAGE_MAX_SIDE`), not yet a per-query parameter.

## 5. Suggested next steps

1. Fix MMQA q2a recall without losing the cost win of classify-join (e.g., multi-label classify `{"labels": [...]}` or general embedding-blocked `sem_join` + verify). Repeat runs ≥ 3 times to account for temperature 1 variance.
2. Add a shared scenario data loader (`data/loader.py`) and/or a fluent Python Dataset API so held-out BigQuery queries can be written quickly during the testat.
3. Improve Animals Q1/Q10 (e.g., model cascade with `gpt-6.1-terra` or higher resolution on uncertain/positive candidates) and Movie Q3 (`sem_score` + threshold tuned on other movies).
4. Record measured cost–accuracy–latency trade-offs in Pareto plots for Part 2.2.
