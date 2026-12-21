# Project progress (catch-up)

Updated: 2026-12-21. This document is compiled from the current code, `git log`, `examples/phase1.md`,
`examples/bench/p1.md` and the sub chats. Confidence labels:

- **[code]** read directly in the code or tests and reproducible (59 offline tests pass).
- **[run]** a number measured in a real run, taken from `examples/` or from a sub chat.
- **[estimate]** computed, not run.

See also: [features.md](features.md) (features) and [edge-cases.md](edge-cases.md) (if situation X happens, the system does Y).

## 1. Requirements and status of the 9 handout queries

The requirement list is `docs/SemBench Queries.pdf`. Only these 9 queries are required.

| Query         | Plan (nodes)                                                             | Status                                                                            | Measured result                                                                                                                                                                |
| ------------- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Movie Q1      | TableScan → SemFilter → Project → Limit(5)                               | Done, real run                                                                    | precision 1.00, recall 1.00; 20 calls, 47.8 s (while still sequential), $0.00071 [run]                                                                                         |
| Movie Q3      | TableScan(where `id = 'taken_3'`) → SemFilter → Count                    | Runs, **not yet accurate**                                                        | predicted 6, gold 14, relative_error 0.57; 120 calls, $0.00135 [run]                                                                                                           |
| E-Commerce q1 | TableScan → SemFilter → Project(id)                                      | Done on a 20-row sample                                                           | precision 1.00, recall 1.00, F1 1.00; 20 calls, 152.2 s (sequential), $0.00060 [run]                                                                                           |
| E-Commerce q3 | TableScan → SemMap → Project(id, category)                               | Done on a sample of 5 brands × 4 rows                                             | ARI 1.00; 20 calls, $0.00072 [run]                                                                                                                                             |
| MMQA q1       | DuckDB view (join + `Role='Bob Whitewood'`) → SemMap(director) → Project | Done, real run                                                                    | director = `Michael Ritchie`, precision 1.0, recall 1.0; 1 call, $0.0000204 [run, per sub chat]                                                                                |
| MMQA q2a      | DISTINCT Track × image → SemFilter → join back on Track to get the ID    | Plan done, **not yet run for real**; `make_client` currently returns `FakeClient` | 600 calls after DISTINCT (versus 1300 without dedup) [estimate]                                                                                                                |
| MMQA q7       | SemFilter(Europe) → DISTINCT Airlines × image → SemFilter(logo)          | Plan done, **not yet run for real**; uses `FakeClient`                            | At most about 8300 calls: 100 + 82×100 [estimate]                                                                                                                              |
| Animals Q1    | TableScan → SemFilter(`{ImagePath:image}`)                               | Real run, 200 images                                                              | First run: predicted 9, gold 11, relative_error 0.18; 200 calls, 304.7 s, $0.0311 [run]. After downscaling images to 960 px: TP 8, FP 1, FN 3, about 152 s [run, per sub chat] |
| Animals Q10   | needs GROUP BY + ORDER BY + LIMIT                                        | **Not done**: `benchmark/animals_q10.py` only has an SQL note                     | —                                                                                                                                                                              |

Which queries need images: Animals Q1, Animals Q10, MMQA q2a, MMQA q7. The remaining queries are text-only.

## 2. What was done, in order

1. **Foundation**: `LLMClient` (a single gateway to the API proxy, tracks cost), `config.yaml`, logging, the course helper's cache.
2. **Semantic operators** `sem_filter`, `sem_map` (instruction contains `{column}`; only mentioned columns reach the model, which avoids leaking labels).
3. **Plan nodes** in the Volcano style: `TableScan` (with `where` pushed down to SQL), `SemFilter`, `SemMap`, `Project`, `Limit`, `Count`.
4. **Sequential → parallel**: `SemFilter` uses a sliding window of 20 requests and keeps the exact row order (see [features.md](features.md)).
5. **Movie Q1/Q3, E-Commerce q1/q3, MMQA q1**: real runs, with the right metric types (precision/recall/F1 for filters, relative error for COUNT, ARI for clustering).
6. **sem_map tolerates JSON errors**: if the model returns broken JSON it asks again, at most 5 times; when the attempts run out it writes `None`.
7. **Images**: `{column:image}` marker, image check before calling the LLM, downscaling images to at most 960 px, JPEG encoding.
8. **Benchmark infrastructure**: base class `QueryBenchmark` (see [features.md](features.md)); all query scripts moved from `scripts/` to `benchmark/`.
9. **Latest commit** `122688b`: image marker + image check. **Everything after it (parallelism, image downscaling, benchmark/, new tests) is not committed** (see `git status`).

## 3. Numbers worth remembering (Animals Q1, 200 images, gold = 11 zebra images)

Source: `examples/bench/p1.md` [run].

| Image sent    | Phrasing                                  | TP  | FP  | FN  | Total errors |
| ------------- | ----------------------------------------- | --- | --- | --- | ------------ |
| original size | v2 "Does this image show a zebra animal?" | 8   | 2   | 3   | 5            |
| 960 px        | v2                                        | 8   | 2   | 3   | 5            |
| original size | v3 "Is there a zebra in this image?"      | 8   | 2   | 3   | 5            |
| 960 px        | v3                                        | 8   | 4   | 3   | 7            |

- Recall is 8/11 in every run: three `IMPALA, ZEBRA` images are always missed. The sub chat remarks that this is a resolution limit (the animal is only about 15–25 px tall); that is the sub chat's remark, not independently confirmed.
- Throughput on 40 rows, 10 workers: original 0.53 call/s, 960 px 0.82 call/s, 640 px 0.94 call/s (640 px gets 1 more FP).
- Number of workers: 5 → 0.41; 10 → 0.60; 20 → 0.56 call/s. Nearly saturated at about 10 workers (40-row sample, a single measurement).
- MMQA logo (100 images, no gold): 960 px and original size agree on 100/100, but only 9/100 images are larger than 960 px, so this comparison **proves nothing**.

The evidence on accuracy is thin: 3 phrasings, a 40-row speed sample, one run per condition.

## 4. Open issues (priorities for you)

1. **Animals Q10** does not exist yet: needs a GROUP BY and ORDER BY node (or run the relational part in DuckDB after SemFilter).
2. **Movie Q3 recall is low** (6/14): the model is too strict about the words "clearly positive". If you tune the prompt, remember to split the tuning set from the evaluation set to avoid overfitting the 120 rows.
3. **`Join`, `sem_join` and `sem_score` are not implemented.** Currently joins are done with DuckDB views in each benchmark script. `node.Join` is only a commented-out stub. 4.**`Limit` on top of `SemFilter` can exceed its limit**: the sliding window has already sent up to 20 requests before the first row is returned, so `LIMIT 5` can cost up to ~20 calls. The test only checks `calls <= 20`. This is a trade-off between speed and early stopping; it needs to go into the optimization section for the defense.
4. **`SemMap` is still sequential** (one row at a time); only `SemFilter` is parallel.
5. **`sem_filter` does not retry** and treats every answer that does not start with `true` as False, even when the model answers in the wrong format (no log).
6. **The 960 px threshold is a constant** (`IMAGE_MAX_SIDE`), not yet a per-query parameter.
7. **Cache**: changing the image encoding (downscale + JPEG) and changing the `_reasoning_effort` formula changed the keys of many requests, so the old cache no longer matches. The impact has not been measured.

## 5. Suggested next steps

1. Decide how to do Animals Q10 (`GroupBy`/`OrderBy` nodes or DuckDB).
2. Write and measure at least one optimization that can be defended: pushdown (done), parallelism (done), image downscaling (done), **classify each image once for the join** (q2a/q7).
3. Commit the uncommitted changes, in groups: parallelism, images, benchmark.
