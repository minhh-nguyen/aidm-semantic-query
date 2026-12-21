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

| Node                                                 | What it does                                                                  | Notes                                                                                                                                                                |
| ---------------------------------------------------- | ----------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TableScan(connection, table, columns, where="")`    | `SELECT columns FROM "table" [WHERE ...]` on DuckDB, returns one dict per row | `where` is **predicate pushdown**: relational filtering in SQL, before the LLM is called. The `where` string is concatenated straight into the SQL (see edge-cases). |
| `SemFilter(instruction, child, client)`              | Keeps the rows for which the LLM answers True                                 | Parallel, see section 3. Exactly 1 request per row.                                                                                                                  |
| `SemMap(instruction, child, client, output_columns)` | Adds new columns from the LLM's JSON answer                                   | Sequential, 1 call per row (plus retries). Returns the enriched row.                                                                                                 |
| `Project(columns, child)`                            | Keeps only the given columns                                                  |                                                                                                                                                                      |
| `Limit(num_rows, child)`                             | Takes at most `num_rows` rows, using `itertools.islice`                       | Stops pulling rows from `child` after enough rows.                                                                                                                   |
| `Count(child, output_column="count")`                | Counts rows, returns 1 row                                                    | **Blocking**: must read all of `child` before returning.                                                                                                             |
| `Join`                                               | **Not implemented** (commented-out stub)                                      | Joins are currently done with DuckDB views inside each script.                                                                                                       |

There is no `GroupBy` or `OrderBy` node yet. `sem_join` and `sem_score` are only skeleton files.

### Vocabulary

- **Predicate pushdown**: push the filter condition down to the lowest possible layer (SQL) so the LLM only processes the remaining rows.
- **Early stopping**: stop calling the LLM as soon as the node above (for example `Limit`) has enough data.
- **Blocking node**: a node that must read all of its input before returning the first result (`Count`).

## 3. Parallel `SemFilter` (sliding window)

- At most **20 requests at the same time** (`window = 20`, equal to the proxy limit), using `ThreadPoolExecutor`.
- **Sliding window** = always keep a window of 20 requests in flight; when the request at the head of the queue finishes, return its row and
  load a new row. This differs from a _batch barrier_ (wait for the whole batch, even the slowest request, before moving to the next batch).
- Results come back in **exactly the input row order**, no matter which request finishes first (tested by `test_kept_rows_keep_input_order`).
- Exactly one call per row (`test_one_call_per_row`).
- Measured: 8 parallel requests take 1.95 s versus about 11 s sequentially; with a 40-row sample, 10 workers reach 0.60 call/s
  and 20 workers 0.56 call/s (saturated, a single measurement).
- Consequence for `Limit`: the window sends up to 20 requests before the first row is returned, so `Limit` can cost up to
  about one window of calls (see edge-cases).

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
- `config.yaml`: `model: gpt-6-luna`, `temperature: 1`, `max_tokens: 512`, `cache: true`, `debug: false`.
  `cache: false` is not supported and raises `NotImplementedError`.
- `setup_logging(config)` turns on DEBUG logging when `debug: true`.

## 7. Benchmark framework (`benchmark.py` and `benchmark/`)

- `QueryBenchmark` is the base class following the **template method** pattern: `run()` fixes the order (read config, create client, `load_data`,
  timed `run_plan`, `evaluate`, `report`), and subclasses write only the query-specific steps.
- Nine files in `benchmark/` (`movie_q1`, `movie_q3`, `ecomm_q1`, `ecomm_q3`, `mmqa_q1`, `mmqa_q2a`, `mmqa_q7`,
  `animals_q1`, `animals_q10`). `animals_q10` is only an SQL note so far.
- Shared scoring functions: `relative_error` (for COUNT), `precision_recall` (for filter/list), `connect_with_tables`.
- A subclass can override `make_client` to use `FakeClient` (no cost). No benchmark does this any more: the eight that have a plan call the real API
  (`examples/RESPONSE.md` records the last run of each).
- Metric type per SemBench: Movie Q3 and Animals Q1/Q10 are **aggregate** queries so they use relative error, with no precision;
  filter/list queries use precision, recall, F1; E-Commerce q3 uses the adjusted rand index.
- Animals Q1 also writes `logs/animals_q1_mismatches.csv` (each wrong image, with the error type `false_positive` or `false_negative`);
  the `logs/` directory is already in `.gitignore`.
- How to run one query (needs VPN and `.env`): `uv run --env-file .env python -m benchmark.movie_q1`.

## 8. Test suite (offline, no API cost)

`uv run python -m pytest` → 59 tests pass (run when this document was written). Test groups:

| File                                              | Checks                                                                                                                                       |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_filter_tablescan.py`                        | TableScan + where, SemFilter drops rows when the model says False, Count, early stop, only mentioned columns reach the model                 |
| `test_parallel_filter.py`                         | output order, 1 call per row                                                                                                                 |
| `test_sem_map.py`                                 | 20 tests: keeps columns, does not modify input, drops duplicate columns, JSON with code fence, broken JSON, empty, real curly braces, images |
| `test_complete_json_retry.py`                     | retry structure, different cache keys, repeating the same request sequence                                                                   |
| `test_image_columns.py`                           | marked columns, missing file, not an image, missing value, unmarked column, two image columns                                                |
| `test_check_image_columns.py`                     | reports the correct failing row number, does not call the LLM                                                                                |
| `test_encode_image.py`, `test_image_downscale.py` | JPEG data URL, downscaling, no enlarging, unreadable image                                                                                   |
| `test_claim_text.py`                              | image column names do not enter the prompt                                                                                                   |
| `test_benchmark.py`                               | step order, `show_time`, the scoring functions                                                                                               |

`FakeClient` (`tests/client/fake_client.py`) records every request and counts calls; tests use it in place of the real API.
