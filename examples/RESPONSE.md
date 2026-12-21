## Run of all benchmarks in benchmark/ (2026-12-21)

Command per query: `uv run --env-file .env python -m benchmark.<name>`. Real API calls
were allowed for this run. Some numbers come from cache hits, so `time` is not a fair speed test.

| Benchmark  | Real LLM | Result                                                                                  | Time        | Calls | Cost (USD) |
| ---------- | -------- | --------------------------------------------------------------------------------------- | ----------- | ----- | ---------- |
| movie_q1   | yes      | precision=1.00 recall=1.00                                                              | 15.4s       | 20    | 0.0006     |
| movie_q3   | yes      | predicted=7 gold=14 relative_error=0.50                                                 | 68.1s       | 120   | 0.0030     |
| ecomm_q1   | yes      | precision=1.00 recall=1.00 f1=1.00 (20-row sample)                                      | 11.5s       | 20    | 0.0007     |
| ecomm_q3   | yes      | ari=1.00 (20-row sample)                                                                | 187.3s      | 20    | 0.0010     |
| mmqa_q1    | yes      | precision=1.00 recall=1.00 (100 rows, 1 call after relational filter)                   | 8.1s        | 1     | 0.00003    |
| animals_q1 | yes      | predicted=11 gold=11 relative_error=0.00; precision=0.73 recall=0.73 (8 TP, 3 FP, 3 FN) | 148.6s      | 200   | 0.0163     |
| mmqa_q2a   | yes      | precision=0.2273 recall=1.0000 (1300 rows, 600 calls)                                   | not printed | 600   | 0.0321     |
| mmqa_q7    | yes      | precision=0.5000 recall=1.0000                                                          | not printed | 2500  | 0.1299     |
| animals_q10 | yes      | precision=0.00 recall=0.00 f1=0.00 (predicted Mombasa/Station_B; 2026-12-22)            | 5.5s        | 200   | 0.0163     |

Notes:

- **Animals Q1 count is right for the wrong reason.** Predicted 11 equals gold 11, but
  the images are not the same: 8 true positives, 3 false positives, 3 false negatives,
  so precision and recall are both 8/11 ≈ 0.73. Mismatches are in `logs/animals_q1_mismatches.csv`.
  Relative error alone hides this, so report precision and recall too.
- **movie_q3 changed from the earlier run** (predicted 6 then, 7 now). The LLM is
  non-deterministic at temperature 1, so single counts vary by run.
- **mmqa_q7 (real API, finished 22:56):** 2500 calls, prompt 832,967 tokens, completion 93,222 tokens, $0.1299. The earlier `FakeClient` count of 8300 was not a real call count.
- **animals_q10 (2026-12-22)** fails because of the image filter, not GroupBy/OrderBy. Gold is a
  tie: Eldoret/Station_A and Kisumu/Station_A with 2 zebra images each. The model missed one
  image at each of them and added a false positive at Mombasa/Station_B and Mombasa/Station_C,
  so two Mombasa stations tied at 2 and the stable sort kept Station_B. The prompt is the same
  as animals_q1, and the 5.5s runtime indicates cache hits, so the printed cost of 0.0163 is
  most likely not new spend.
- `mmqa_q1` time is from an uncached rerun (cache file moved aside, then regenerated): 8.1s for one call. The earlier 0.0s was a cache hit.
- Monthly budget was 99% remaining before this run. Real-API cost in this run was about $0.02.
