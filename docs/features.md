# Engine features

Describes what the current code does, read from `src/aidm_semantic_query/` and `benchmark/`. Special
situations (if X then Y) are in [edge-cases.md](edge-cases.md); the status of each query is in [progress.md](progress.md).

## 1. How a query runs

Each query is a **plan**: a chain of nodes, where each node is a generator (`__iter__`) that pulls rows from `child`
when needed and passes rows up to its parent. This is the **Volcano model** (iterator model): rows flow one at a time,
so a node higher up can stop early and the nodes below will not compute any more.

```text
TableScan  →  SemFilter  →  Project  →  Limit        (for example Movie Q1)
 DuckDB       calls LLM     cuts columns  islice
```

The relational part runs on DuckDB (or pandas); the semantic part calls the LLM through `LLMClient`.
The interface is Python; there is no separate query language.

## 2. Plan nodes (`plan/node.py`)

| Node                                                                      | What it does                                                                                              | Notes                                                                                                                                                                  |
| ------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TableScan(connection, table, columns, where="")`                         | `SELECT columns FROM "table" [WHERE ...]` on DuckDB, returns one dict per row                             | `where` is **predicate pushdown**: relational filtering in SQL, before the LLM is called. The `where` string is concatenated straight into the SQL (see edge-cases).   |
| `SemFilter(instruction, child, client)`                                   | Keeps the rows for which the LLM answers True                                                             | Parallel (sliding window of 20), see section 3. 1 request per row (plus retries on malformed answers).                                                                 |
| `SemMap(instruction, child, client, output_columns)`                      | Adds new columns from the LLM's JSON answer                                                               | Parallel (sliding window of 20), see section 3. 1 request per row (plus retries). Returns the enriched row.                                                            |
| `Join(instruction, classified_child, label_child, label_column, client)`  | Single-label semantic join: classifies each row of `classified_child` into distinct labels of `label_child` | **Blocking**. Uses `sem_classify` (20 workers, one call per row of `classified_child` instead of per pair). Yields `{**row, **label_row}` for every matching label row. |
| `Project(columns, child)`                                                 | Keeps only the given columns                                                                              |                                                                                                                                                                        |
| `Limit(num_rows, child)`                                                  | Takes at most `num_rows` rows, using `itertools.islice`                                                   | Stops pulling rows from `child` after enough rows.                                                                                                                     |
| `Count(child, output_column="count")`                                     | Counts rows, returns 1 row                                                                                | **Blocking**: must read all of `child` before returning.                                                                                                               |
| `GroupBy(group_columns, child, row_count_column="row_count")`             | Groups rows by `group_columns` and yields one row per group with its row count (`COUNT(*)`)               | **Blocking**: uses `collections.Counter`.                                                                                                                              |
| `OrderBy(sort_column, child, descending=False)`                           | Sorts all rows of `child` by `sort_column`                                                                | **Blocking**: Python `sorted()` (stable: ties keep input order).                                                                                                       |

`sem_join` (general pairwise/embedding join) and `sem_score` are still skeleton files.

### Vocabulary

- **Predicate pushdown**: push the filter condition down to the lowest possible layer (SQL) so the LLM only processes the remaining rows.
- **Early stopping**: stop calling the LLM as soon as the node above (for example `Limit`) has enough data.
- **Blocking node**: a node that must read all of its input before returning the first result (`Join`, `Count`, `GroupBy`, `OrderBy`).

## 3. Parallel `SemFilter` and `SemMap` (sliding window)

- At most **20 requests at the same time** (`window = 20`, equal to the proxy limit), using `ThreadPoolExecutor`.
- **Sliding window** = always keep a window of 20 requests in flight; when the request at the head of the queue finishes, return its row and
  load a new row. This differs from a _batch barrier_ (wait for the whole batch, even the slowest request, before moving to the next batch).
- Results come back in **exactly the input row order**, no matter which request finishes first (tested by `test_kept_rows_keep_input_order`).
- `sem_classify` (used by `Join`) also runs up to 20 workers concurrently via `ThreadPoolExecutor.map()`, preserving row order.
- Exactly one call per row on clean answers (`test_one_call_per_row`).
- Measured (`examples/bench/p2.md`, 2026-12-25): `movie_q1` 15.4s → 1.8s (~8.6x), `ecomm_q1` 11.5s → 1.1s (~10x), `movie_q3` 68.1s → 7.5s (~9x).
  On a 40-row Animals sample, 10 workers reach 0.60 call/s and 20 workers 0.56 call/s (saturated, single measurement).
- Consequence for `Limit`: the window sends 20 requests ahead before the first row is returned, so a small `LIMIT` can cost ~20–21 calls
  (see edge-cases and `test_limit_stops_sem_map_early`).

## 4. Semantic operators (`sem_ops/`)

### Instruction syntax

Columns are mentioned in curly braces:

```text
"Is this review clearly positive? Review: {reviewText}"
"Does this image contain a zebra? {ImagePath:image}"
```

- `{column_name}` is a text column; `{column_name:image}` is a column holding an **image file path**.
- Only the mentioned columns are sent to the model. This way label columns (for example `Species`, `brandName`) never leak.
  An instruction may only mention columns that `TableScan` selected.
- `str.format` is not used, so real curly braces such as `{"stars": 5}` in an instruction cause no error.
- In the "claim" sentence sent to the model, `{column}` is replaced by the column name, while `{column:image}` is **removed entirely** (replaced by an empty string),
  so that a column name such as `ImagePath` does not leak into the prompt.

### `sem_filter(df, instruction, client)`

- For each row: sends the system prompt "Answer with exactly one word: True or False" together with the context and the claim.
- `parse_bool_answer`: takes the answer, `strip().lower()`, drops a trailing period. Returns True for `true`, False for `false`, and None for anything else.
- `complete_bool`: a None answer is sent back with the reminder "Answer with exactly one word: True or False." and retried, at most `1 + MAX_RETRIES` = 6 calls. After that the row is dropped and a warning is logged.
- Returns the rows whose result is True.

### `sem_map(df, instruction, client, output_columns)`

- `output_columns = {new_column_name: description}`; the model is asked to return **one JSON object** with exactly those keys.
- Strips a ` ```json ` code fence if present (`strip_code_fence`).
- **Retry on broken JSON** (`complete_json`): at most `1 + MAX_RETRIES = 6` calls. On each retry it appends the bad answer
  and the request "Return only a JSON object with the keys [...]" to the conversation, so **each attempt has a different cache key**
  (test: `test_each_retry_request_has_a_new_cache_key`). When the attempts run out and it is still broken, every key gets `None` and the pipeline moves on.
- An output column with the same name as an input column replaces that column. The input data is not modified (`test_sem_map_does_not_modify_input`).

### `sem_classify(df, instruction, labels, client, output_column="label")`

- Assigns each row one label from a fixed list of strings (`labels`), or `None` if no label fits (`NO_LABEL = "none"`).
- Asks for `{"label": ...}` via `complete_json` (up to `1 + MAX_RETRIES = 6` calls).
- `match_label(answer_label, labels)` matches using `strip().casefold()` and returns the canonical spelling from `labels`; substrings, extra words, punctuation, and non-strings return `None`.
- Runs up to 20 requests concurrently with `ThreadPoolExecutor(max_workers=20)` and preserves input row order and index.
- Stores the result in a `pd.Series(..., dtype=object)` so `None` is not coerced to `NaN`.

## 5. Image support (image modality)

- The **`{column:image}` marker** decides which column is an image. The decision belongs to the query writer; it is not guessed from the values.
- Images are sent as **base64 data URLs** in the message `content` (`image_url`). The proxy accepts this format
  (Animals Q1 was run for real with 200 images).
- **Downscale before sending**: the longest side is at most `IMAGE_MAX_SIDE = 960` px, keeping the aspect ratio (`cv2.INTER_AREA`),
  never enlarging; always re-encoded as JPEG quality 90. Reason: measured on 40 rows, 960 px was about 55% faster
  with unchanged accuracy.
- **Check before calling the LLM**: `check_image_columns(df, image_columns)` walks every image cell before the plan runs, to
  avoid spending money and only then finding a bad row. Animals Q1 calls this function. The nodes (`SemFilter`) do not call it themselves; they check
  each row when they reach it.
- A message with images has `content` as a list `[text part, image parts...]`; a text-only message is still a plain string,
  so text-only prompts do not change.
- **An image column never falls back to text**: if the image cannot be read, an error is raised and the path is not sent as text
  (because then the model would answer without seeing the image, and nobody would know).

## 6. `LLMClient` (`llm/client.py`)

- The only path to the API proxy: `complete(messages) -> str`, records `stats` (number of calls, tokens, cost).
- `stats` is updated under a `threading.Lock`, because `SemFilter` calls from several threads.
- The cache is handled by the course helper `execute_chat_completions_request`; the key is the SHA-256 of the request JSON, stored in
  `src/aidm_semantic_query/utils/openai_cache/`. A cached response still carries `usage`, so a re-run reports the same cost.
- **Reasoning effort is chosen by text length** (images not counted): under 100 characters `none`, under 1000 `low`, otherwise `medium`.
- Proxy-specific parameters: `max_completion_tokens` (not `max_tokens`), `temperature = 1`, `reasoning_effort`.
- Empty `content` (`None`, for example when tokens run out) → returns an empty string.
- `config.yaml`: `model: gpt-6-luna`, `temperature: 1`, `max_tokens: 1024`, `cache: true`, `debug: false`.
  `cache: false` is not supported and raises `NotImplementedError`.
- `setup_logging(config)` turns on DEBUG logging when `debug: true`.

## 7. Benchmark framework (`benchmark.py` and `benchmark/`)

- `QueryBenchmark` is the base class following the **template method** pattern: `run()` fixes the order (read config, create client, `load_data`,
  timed `run_plan`, `evaluate`, `report`), and subclasses write only the query-specific steps.
- Nine files in `benchmark/` (`movie_q1`, `movie_q3`, `ecomm_q1`, `ecomm_q3`, `mmqa_q1`, `mmqa_q2a`, `mmqa_q7`,
  `animals_q1`, `animals_q10`). All nine have working plans and call the real API.
- Shared scoring functions: `relative_error` (for COUNT), `precision_recall` (for filter/list), `connect_with_tables`.
- `QueryBenchmark.print_footer()` always prints `time=...s` followed by `client.stats` (the old `show_time` toggle was removed).
  A run answered from the API cache prints a time near zero, which is not a speed measurement.
- Metric type per SemBench: Movie Q3 and Animals Q1 use relative error (Q1 also writes a mismatch CSV so precision/recall can be checked);
  Animals Q10 is scored all-or-nothing (exact match against tied gold top stations); filter/list queries use precision, recall, F1; E-Commerce q3 uses the adjusted rand index.
- Animals Q1 also writes `logs/animals_q1_mismatches.csv` (each wrong image, with the error type `false_positive` or `false_negative`);
  the `logs/` directory is already in `.gitignore`.
- How to run one query (needs VPN and `.env`): `uv run --env-file .env python -m benchmark.movie_q1`.

## 8. Test suite (offline, no API cost)

`uv run python -m pytest` → **123 tests pass** (14 files). Test groups:

| File                                              | Count | Checks                                                                                                                                       |
| ------------------------------------------------- | ----: | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_filter_tablescan.py`                        |     6 | TableScan + where, SemFilter drops rows when the model says False, Count, early stop, only mentioned columns reach the model                 |
| `test_parallel_filter.py`                         |     2 | output order, 1 call per row                                                                                                                 |
| `test_sem_filter_retry.py`                        |    13 | `parse_bool_answer`, clean True/False, retry malformed answer with reminder, drop with warning after max retries                             |
| `test_sem_map.py`                                 |    20 | keeps columns, does not modify input, parallel `Limit` (~21 calls), JSON with code fence, broken JSON, empty, real curly braces, images     |
| `test_complete_json_retry.py`                     |     6 | retry structure, different cache keys, repeating the same request sequence                                                                   |
| `test_sem_classify.py`                            |    35 | `match_label`, casefold, retries, `None` preservation, empty frame, index/columns, images, missing file, bad instruction                     |
| `test_join.py`                                    |    10 | label join fan-out, dropping `none`, 1 call per row not per pair, label dedup, empty sides, single iteration per child                       |
| `test_groupby_orderby.py`                         |     6 | `GroupBy` counts/custom column/empty, `OrderBy` asc/desc/stable ties, Q10 relational chain                                                   |
| `test_image_columns.py`                           |    10 | marked columns, missing file, not an image, missing value, unmarked column, two image columns                                                |
| `test_check_image_columns.py`                     |     5 | reports the correct failing row number, does not call the LLM                                                                                |
| `test_encode_image.py`, `test_image_downscale.py` |     6 | JPEG data URL, downscaling, no enlarging, unreadable image (3 tests each)                                                                    |
| `test_claim_text.py`                              |     1 | image column names do not enter the prompt                                                                                                   |
| `test_benchmark.py`                               |     3 | step order, always prints `time=`, the scoring functions                                                                                     |

`FakeClient` (`tests/client/fake_client.py`) records every request and counts calls; tests use it in place of the real API.
