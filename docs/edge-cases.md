# Edge cases: if situation X happens, the system does Y

Each row: situation → behavior → evidence. Evidence labels:

- **[test]** an offline test checks it.
- **[code]** read from the code, no dedicated test yet.
- **[run]** observed in a real run.
- **[unverified]** inferred, not verified.

"Early error" means the error happens **before** the first request, so it costs no API money.

## 1. Instruction

| Situation                                                          | Behavior                                                                                                                         | Evidence                                                         |
| ------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| Instruction has no `{...}` at all                                  | `ValueError: instruction names no column`; early error                                                                           | [test] `test_sem_map_rejects_bad_instruction_before_any_request` |
| Instruction mentions a column that is not in the DataFrame         | `ValueError` listing the missing columns and the columns that exist; early error                                                 | [code] `parse_columns`                                           |
| A column is mentioned several times                                | Sent only once, keeping the order of first appearance                                                                            | [code] `dict.fromkeys`                                           |
| Instruction contains real curly braces, for example `{"stars": 5}` | Kept as is, no error (`str.format` is not used)                                                                                  | [test] `test_sem_map_allows_literal_braces_in_instruction`       |
| Instruction mentions a label column (for example `Species`)        | The label column **is sent to the model**; it can only be avoided by not mentioning it and not putting it in `TableScan.columns` | [test] `test_only_named_columns_reach_the_model`                 |
| `{column:image}` and `{column}` both appear for one column         | The column is treated as an image; both places in the claim are replaced by an empty string                                      | [code]                                                           |
| Unknown marker such as `{column:video}`                            | Does not match the pattern, so it is not treated as a column; if it is the only placeholder, the error is "names no column"      | [code]                                                           |

## 2. Images

| Situation                                                                        | Behavior                                                                                                         | Evidence                                                                         |
| -------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| A `:image` column has the value `None` or `NaN` (float)                          | `ValueError: missing value`                                                                                      | [test] `test_marked_missing_value_raises`                                        |
| Value is not `str`/`Path` (number, bytes, `pd.NA`)                               | `TypeError: not a file path`                                                                                     | [code]                                                                           |
| Empty string or only whitespace                                                  | `ValueError: empty path`                                                                                         | [code]                                                                           |
| File does not exist                                                              | `FileNotFoundError`, with the column name and the path                                                           | [test] `test_marked_missing_file_raises`                                         |
| File exists but is not an image (`.txt`, no extension)                           | `ValueError: not an image file`                                                                                  | [test] `test_marked_text_file_raises`, `test_file_without_extension_is_rejected` |
| Unknown extension that `mimetypes` cannot guess                                  | `ValueError`                                                                                                     | [test] `test_marked_unknown_extension_raises`                                    |
| Extension is an image but the content is corrupt (OpenCV cannot decode it)       | `ValueError: cannot decode image file`                                                                           | [test] `test_undecodable_image_raises`                                           |
| Format that OpenCV cannot read (for example some GIFs)                           | Falls into the row above: `ValueError: cannot decode`                                                            | [unverified] real GIF/WebP not tried yet                                         |
| Image with a long side over 960 px                                               | Shrunk to exactly 960 px, keeping the aspect ratio                                                               | [test] `test_large_image_is_shrunk_to_max_side`                                  |
| Image smaller than 960 px                                                        | Not enlarged, but still re-encoded as JPEG q90 (PNG becomes JPEG, the alpha channel is dropped)                  | [test] `test_small_image_is_not_enlarged`; the format change is [code]           |
| A column that is **not** marked but contains a path to a real image              | `ValueError` with the hint "mark it as {column:image}" (avoids sending the path as text)                         | [test] `test_unmarked_image_path_raises_with_hint`                               |
| Unmarked column, path looks like an image but the file **does not exist**        | Sent as text, **no error**, the model answers without seeing the image                                           | [code] known limitation                                                          |
| One instruction with two image columns                                           | Two image parts in column order; the text says "(attached image 1)", "(attached image 2)"                        | [test] `test_two_marked_columns_give_two_parts_in_order`                         |
| `check_image_columns` meets a bad cell                                           | Error with the prefix `row N:`; stops at the first bad cell                                                      | [test] `test_missing_file_in_middle_reports_row_1`                               |
| `check_image_columns` meets a `TypeError` (cell is not a path)                   | The error propagates **without** a row number (the function only wraps `ValueError` and `FileNotFoundError`)     | [code] small gap                                                                 |
| `check_image_columns` with an empty set of image columns                         | Does nothing, even if the data has wrong paths                                                                   | [test] `test_no_marked_columns_skips_validation`                                 |
| A plan runs without `check_image_columns` (for example q7)                       | A bad image only shows up when that row is reached; earlier calls have already cost money (but are in the cache) | [code]                                                                           |
| `check_image_columns` reads and encodes every image and then discards the result | Costs disk-read time and CPU; acceptable for 200 images                                                          | [code]                                                                           |

### Image data per scenario

| Scenario | Problem                                                                            | Current handling                                                                                                                                                                            |
| -------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Animals  | `ImagePath` in the CSV points to `/home/jiale/SemBench/...` (the author's machine) | `run_q1` replaces the prefix with `SemBench/files/animals/data/sf_200`. If the file is still missing after the replacement, `check_image_columns` reports an error at the first row. [code] |
| MMQA     | `image_filepath` has the prefix `PWD/`                                             | q2a and q7 list the `images/` directory and build the `uri` column from the real paths, not using the `image_filepath` column. [code]                                                       |
| MMQA     | Ground truth has only the **file name**, the result has the full path              | `evaluate` compares `Path(uri).name`. [code]                                                                                                                                                |
| MMQA q2a | Image extension                                                                    | The script accepts only `.png` and `.jpg`; q7 accepts every extension in `IMAGE_SUFFIXES`. [code]                                                                                           |
| MMQA q2a | `{uri}` without `:image` (fixed in commit `19db826`; q2a now uses `{uri:image}`)   | If the marker is left out, a real image file raises a `ValueError` asking for it. [code]                                                                                                    |

## 3. Model answers

| Situation                                                                                    | Behavior                                                                                                   | Evidence                                                                                                     |
| -------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `sem_filter`: returns `True`, `true.`, ` TRUE\n`                                             | Treated as True                                                                                            | [code] `parse_bool_answer`                                                                                   |
| `sem_filter`: returns `False` (clean) | Row dropped, no log | [code] `complete_bool` |
| `sem_filter`: returns `not true`, junk text, an empty string, or `content = None` | Asked again like `sem_map` (at most 5 retries, 6 calls); after that the row is dropped with a warning log | [code] `complete_bool` |
| `sem_filter`: returns `truelove` or a sentence that starts with "true" | Asked again (only the whole answer `true` / `false` is accepted) | [code] `parse_bool_answer` |
| `sem_map`: valid JSON with all keys                                                          | Used immediately                                                                                           | [test] `test_map`                                                                                            |
| `sem_map`: JSON wrapped in ` ```json `                                                       | Fence stripped, then parsed                                                                                | [test] `test_sem_map_accepts_fenced_json`                                                                    |
| `sem_map`: broken JSON, missing keys, or not an object                                       | Asks again, with the bad answer and a format reminder attached; at most 5 retries (6 calls)                | [test] `test_retry_appends_bad_answer_and_format_correction`, `test_good_answer_on_retry_is_returned`        |
| `sem_map`: still broken after 5 retries                                                      | Every key gets `None`, with a warning log; **other rows are not lost**                                     | [test] `test_all_failures_return_none_after_max_retries`, `test_sem_map_bad_answer_does_not_lose_other_rows` |
| `sem_map`: the model returns an empty string                                                 | No error; handled like broken JSON                                                                         | [test] `test_sem_map_empty_answer_does_not_raise`                                                            |
| `sem_map`: the input DataFrame is empty                                                      | Returns an empty DataFrame that still has all output columns                                               | [test] `test_sem_map_empty_input_keeps_output_columns`                                                       |
| `sem_map`: an output column has the same name as an input column                             | The new column replaces the old one                                                                        | [test] `test_sem_map_overwrites_existing_column`                                                             |
| Re-running the same query                                                                    | Same request sequence, so it hits the cache and reports the same cost                                      | [test] `test_rerun_sends_the_same_request_sequence`                                                          |
| Request-level error (HTTP, timeout)                                                          | `complete_json` does not catch it; the error propagates. Not yet checked whether the course helper retries | [unverified]                                                                                                 |

## 4. Plan nodes

| Situation                                                    | Behavior                                                                                                                                                              | Evidence                                       |
| ------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| `Count` over a child with no rows                            | Returns `{count: 0}`                                                                                                                                                  | [test] `test_count_is_zero_when_no_row_passes` |
| `Count` placed on `SemFilter`                                | Must wait for every request to finish; no early stop                                                                                                                  | [code] (blocking node)                         |
| `Limit` on `SemFilter`                                       | Stops once `LIMIT n` rows are reached, but the window of 20 requests was already sent, so it can cost up to ~20 calls even for a small `n`                            | [test] only asserts `calls <= 20`              |
| `Limit` on `SemMap`                                          | Stops at exactly that many rows, no further calls                                                                                                                     | [test] `test_limit_stops_sem_map_early`        |
| A request in `SemFilter` raises an error                     | The error surfaces when that row is taken out; in-flight requests still run to completion (and are billed) because the `with ThreadPoolExecutor` block waits for them | [code] inferred from the structure, not tested |
| `Project` asks for a column that does not exist              | `KeyError`                                                                                                                                                            | [code]                                         |
| `TableScan` with a `where` built from external data          | **SQL injection risk**: the string is concatenated straight into SQL. Use only strings you wrote yourself                                                             | [code]                                         |
| `TableScan` reading a large table                            | `fetchall()` loads the whole result into memory before returning the first row                                                                                        | [code]                                         |
| Two queries share one DuckDB connection                      | Safe because `fetchall()` finishes the query before another node uses the connection                                                                                  | [code]                                         |
| DuckDB comparing column names                                | Case-insensitive, but the keys of the row dict are case-sensitive                                                                                                     | [run] MMQA sub chat                            |
| `SemFilter` placed after a join that returns an empty result | Building the DataFrame from the node needs an explicit `columns=[...]`, otherwise the column names can be lost                                                        | [run] MMQA sub chat                            |

## 5. Client, cache, cost

| Situation                                                            | Behavior                                                                                  | Evidence                      |
| -------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | ----------------------------- |
| `cache: false` in `config.yaml`                                      | `NotImplementedError` (the course helper always caches)                                   | [code]                        |
| Request already in the cache                                         | The proxy is not called, but `usage` is still added to `stats`                            | [code]                        |
| Changing the image encoding (downscale, JPEG) or changing the prompt | The cache key changes, every old image request becomes a miss and costs money again       | [code]; impact not measured   |
| Does downscaling hurt accuracy?                                      | Animals Q1: unchanged with phrasing v2 (8/2/3), more FPs with v3 (4 versus 2)             | [run] `examples/bench/p1.md`  |
| Cache holds base64 images                                            | About 39 KB per image before further compression; q7 can reach hundreds of MB             | [estimate]                    |
| Several threads update `stats`                                       | Protected by a lock, so the numbers do not drift                                          | [code] `_stats_lock`          |
| Long text raises the reasoning effort                                | Under 100 characters `none`, under 1000 `low`, from 1000 `medium`; images are not counted | [code]                        |
| Proxy rejects `max_tokens`, `temperature=0`, `effort`                | Uses `max_completion_tokens`, `temperature=1`, `reasoning_effort`                         | [run] tried against the proxy |
| More than 20 concurrent requests                                     | The proxy caps at 20; `SemFilter` keeps exactly 20                                        | [code]                        |

## 6. Data and scoring

| Situation                                                             | Behavior                                                                                                                                                                                              | Evidence                                          |
| --------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| COUNT with gold = 0                                                   | `relative_error` = `inf` if predicted is not 0, and 0.0 if it is also 0                                                                                                                               | [test] `test_relative_error_and_precision_recall` |
| Returned set or gold is empty                                         | `precision_recall` returns 0.0 for the empty side, no division by 0                                                                                                                                   | [test] same test as above                         |
| Aggregate queries (Movie Q3, Animals Q1/Q10)                          | No precision/recall; only relative error                                                                                                                                                              | [code]                                            |
| E-Commerce sample `head(20)`                                          | Can have 0 gold rows → precision and recall are 0; so the sample keeps **every gold row** and adds random negative rows (seed 0). This sample is biased, so precision/recall look higher than reality | [run]                                             |
| E-Commerce `productDescriptors` is a struct                           | The script flattens it into a `description` column with pandas before building the DuckDB table                                                                                                       | [code]                                            |
| E-Commerce descriptions contain HTML tags                             | Still sent verbatim; not cleaned yet                                                                                                                                                                  | [run]                                             |
| MMQA q2a: "Santa Anita Park" and "Oak Tree at Santa Anita Park"       | They are two different strings, **not merged**                                                                                                                                                        | [run] MMQA sub chat                               |
| MMQA q7: the original SQL has no Europe condition, but `q7.json` does | The plan filters Europe first (fewer pairs). This is a choice that has to be explained at the defense                                                                                                 | [run] MMQA sub chat                               |
| MMQA q7: ground truth is a pair (Airlines, image) with no ID          | The plan does not join back to the airports table                                                                                                                                                     | [run] MMQA sub chat                               |
| Running a benchmark with `FakeClient`                                 | The result is meaningless (always True); use it only to check that the plan runs and to count calls                                                                                                   | [code]                                            |
| `get_aidm_user()`                                                     | No longer has `print(os.environ)` (grep finds no `print(` in `config.py`); never prints `.env`                                                                                                        | [code]                                            |

## 7. Known gaps, not handled yet

1. `sem_filter` treats a badly formatted answer as unclear: it retries, then drops the row with a warning log (it no longer returns False silently).
2. An unmarked column pointing to a nonexistent image is sent as text.
3. `check_image_columns` does not attach a row number to `TypeError`.
4. The window of 20 requests makes a small `LIMIT` still cost about 20 calls.
5. `SemMap` is still sequential (one row at a time); only `SemFilter` is parallel. `Join`, `GroupBy`, `OrderBy` do not exist yet.
6. The 960 px threshold is fixed, not chosen per query.
