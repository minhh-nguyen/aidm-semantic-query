# Project progress (catch-up)

Updated: 2026-12-21. This document is compiled from the current code, `git log`, `examples/RESPONSE.md`
(a run of every benchmark on 2026-12-21), `examples/bench/p1.md` and the sub chats. Confidence labels:

- **[code]** read directly in the code or tests and reproducible (59 offline tests pass).
- **[run]** a number measured in a real run, taken from `examples/` or from a sub chat.
- **[estimate]** computed, not run.

See also: [features.md](features.md) (features) and [edge-cases.md](edge-cases.md) (if situation X happens, the system does Y).

## 1. Requirements and status of the 9 handout queries

The requirement list is `docs/SemBench Queries.pdf`. Only these 9 queries are required.
All numbers below come from `examples/RESPONSE.md` unless noted. At temperature 1 the model is
not deterministic, so single counts vary from run to run.

| Query         | Plan (nodes)                                                             | Status                                                       | Measured result [run]                                                                                                                                      |
| ------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Movie Q1      | TableScan → SemFilter → Project → Limit(5)                               | Done                                                         | precision 1.00, recall 1.00; 20 calls, $0.0006                                                                                                             |
| Movie Q3      | TableScan(where `id = 'taken_3'`) → SemFilter → Count                    | Runs, **not yet accurate**                                   | predicted 7, gold 14, relative_error 0.50; 120 calls, $0.0030. Earlier run: predicted 6 (0.57)                                                             |
| E-Commerce q1 | TableScan → SemFilter → Project(id)                                      | Done on a 20-row sample                                      | precision 1.00, recall 1.00, F1 1.00; 20 calls, $0.0007                                                                                                    |
| E-Commerce q3 | TableScan → SemMap → Project(id, category)                               | Done on a 20-row sample (5 brands × 4 rows)                  | ARI 1.00; 20 calls, $0.0010                                                                                                                                |
| MMQA q1       | DuckDB view (join + `Role='Bob Whitewood'`) → SemMap(director) → Project | Done                                                         | precision 1.00, recall 1.00; 1 call, $0.00003                                                                                                              |
| MMQA q2a      | DISTINCT Track × image → SemFilter → join back on Track to get the ID    | Runs for real, **precision is low**                          | precision 0.2273, recall 1.0000 (1300 rows, 600 calls), $0.0321                                                                                            |
| MMQA q7       | SemFilter(Europe) → DISTINCT Airlines × image → SemFilter(logo)          | Runs for real, **precision is low**                          | precision 0.5000, recall 1.0000; 2500 calls (832,967 prompt tokens), $0.1299. The earlier "8300 calls" was an estimate from `FakeClient`, not a real count |
| Animals Q1    | TableScan → SemFilter(`{ImagePath:image}`)                               | Runs for real, 200 images                                    | predicted 11, gold 11, relative_error 0.00, **but** 8 TP, 3 FP, 3 FN (precision 0.73, recall 0.73); 200 calls, 148.6 s, $0.0163                            |
| Animals Q10   | needs GROUP BY + ORDER BY + LIMIT                                        | **Not done**: `benchmark/animals_q10.py` is only an SQL note | —                                                                                                                                                          |

Which queries need images: Animals Q1, Animals Q10, MMQA q2a, MMQA q7. The remaining queries are text-only.

**Animals Q1's count is right for the wrong reason.** Predicted 11 equals gold 11, but the images are
not the same ones. The count-only metric (relative error) hides this, so report precision and recall too.
The mismatches are listed in `logs/animals_q1_mismatches.csv`.

## 2. What was done, in order

1. **Foundation**: `LLMClient` (a single gateway to the API proxy, tracks cost), `config.yaml`, logging, the course helper's cache.
2. **Semantic operators** `sem_filter`, `sem_map` (instruction contains `{column}`; only mentioned columns reach the model, which avoids leaking labels).
3. **Plan nodes** in the Volcano style: `TableScan` (with `where` pushed down to SQL), `SemFilter`, `SemMap`, `Project`, `Limit`, `Count`.
4. **Sequential → parallel**: `SemFilter` uses a sliding window of 20 requests and keeps the exact row order (see [features.md](features.md)).
5. **Movie Q1/Q3, E-Commerce q1/q3, MMQA q1**: real runs, with the right metric types (precision/recall/F1 for filters, relative error for COUNT, ARI for clustering).
6. **sem_map tolerates JSON errors**: if the model returns broken JSON it asks again, at most 5 times; when the attempts run out it writes `None`.
7. **Images**: `{column:image}` marker, image check before calling the LLM, downscaling images to at most 960 px, JPEG encoding.
8. **Benchmark infrastructure**: base class `QueryBenchmark` (see [features.md](features.md)); all query scripts moved from `scripts/` to `benchmark/`.
9. **Real runs of all benchmarks** (`examples/RESPONSE.md`): including MMQA q2a and q7, which now use the real client and `{uri:image}`.
10. **Commits**: the code is committed (`122688b` image marker, `28a4453` benchmark base class, downscaling and tests, `4326f5a` benchmark results). At the time of this check `git status` shows only edits to `docs/` and `examples/` uncommitted.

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

1. **MMQA q2a and q7 have low precision** (0.23 and 0.50) with recall 1.0: the pairwise judgment "is this the logo of X?" accepts too many pairs. q7 also cost $0.13 for 2500 calls. This is the best target for an optimization, for example classifying each image once ("which of these names is the logo?") instead of judging every (name, image) pair.
2. **Animals Q10** does not exist yet: needs a GROUP BY and ORDER BY node (or run the relational part in DuckDB after SemFilter).
3. **Movie Q3 recall is low** (6–10 predicted out of 14 across 10 runs): the model is too strict about the words "clearly positive". If you tune the prompt, split the tuning set from the evaluation set to avoid overfitting the 120 rows. Next idea: score 0–10 plus a threshold (`sem_score`), tuned on other movies.
4. **`Join`, `sem_join` and `sem_score` are not implemented.** Currently joins are done with DuckDB views in each benchmark script. `node.Join` is only a commented-out stub.
5. **`Limit` on top of `SemFilter` can exceed its limit**: the sliding window has already sent up to 20 requests before the first row is returned, so `LIMIT 5` can cost up to ~20 calls. The test only checks `calls <= 20`. This is a trade-off between speed and early stopping; it needs to go into the optimization section for the defense.
6. **`SemMap` is still sequential** (one row at a time); only `SemFilter` is parallel.
7. **`sem_filter` does not retry** and treats every answer that does not start with `true` as False, even when the model answers in the wrong format (no log).
8. **The 960 px threshold is a constant** (`IMAGE_MAX_SIDE`), not yet a per-query parameter.
9. **Cache**: changing the image encoding (downscale + JPEG) and changing the `_reasoning_effort` formula changed the keys of many requests, so the old cache no longer matches. The impact has not been measured.

## 5. Suggested next steps

1. Improve MMQA q2a/q7 precision and cost with a defensible optimization (classify each image once for the join), and measure precision, recall and calls before and after.
2. Decide how to do Animals Q10 (`GroupBy`/`OrderBy` nodes or DuckDB).
3. Try the score-plus-threshold filter on Movie Q3 (tune on other movies, evaluate on `taken_3`).
4. Commit the doc and example edits.
