## Run of all benchmarks in benchmark/ (2026-12-21)

Command per query: `uv run --env-file .env python -m benchmark.<name>`. Real API calls
were allowed for this run. Some numbers come from cache hits, so `time` is not a fair speed test.

| Benchmark  | Real LLM        | Result                                                                                | Time        | Calls | Cost (USD) |
| ---------- | --------------- | ------------------------------------------------------------------------------------- | ----------- | ----- | ---------- |
| movie_q1   | yes             | precision=1.00 recall=1.00                                                            | 15.4s       | 20    | 0.0006     |
| movie_q3   | yes             | predicted=7 gold=14 relative_error=0.50                                               | 68.1s       | 120   | 0.0030     |
| ecomm_q1   | yes             | precision=1.00 recall=1.00 f1=1.00 (20-row sample)                                    | 11.5s       | 20    | 0.0007     |
| ecomm_q3   | yes             | ari=1.00 (20-row sample)                                                              | 187.3s      | 20    | 0.0010     |
| mmqa_q1    | yes             | precision=1.00 recall=1.00 (100 rows, 1 call after relational filter)                 | 8.1s        | 1     | 0.00003    |
| animals_q1 | yes             | predicted=11 gold=11 relative_error=0.00, but 3 false positives and 3 false negatives | 148.6s      | 200   | 0.0163     |
| mmqa_q2a   | yes             | precision=0.2273 recall=1.0000 (1300 rows, 600 calls)                                 | not printed | 600   | 0.0321     |
| mmqa_q7    | no (FakeClient) | precision=0.0006 recall=1.0000                                                        | n/a         | 8300  | 0          |

Notes:

- **Animals Q1 count is right for the wrong reason.** Predicted 11 equals gold 11, but
  the images are not the same: 8 true positives, 3 false positives, 3 false negatives,
  so precision and recall are both 8/11 ≈ 0.73. Mismatches are in `logs/animals_q1_mismatches.csv`.
  Relative error alone hides this, so report precision and recall too.
- **movie_q3 changed from the earlier run** (predicted 6 then, 7 now). The LLM is
  non-deterministic at temperature 1, so single counts vary by run.
- **mmqa_q7 is still running (real API, started 22:18); its row is pending.** Its row above is the old `FakeClient` run, which answers "True" to everything, so its precision value is meaningless. Do not report it as a result.
- **animals_q10** has no code (comments only) and was not run.
- `mmqa_q1` time is from an uncached rerun (cache file moved aside, then regenerated): 8.1s for one call. The earlier 0.0s was a cache hit.
- Monthly budget was 99% remaining before this run. Real-API cost in this run was about $0.02.
