## First try with Q1 movie

```sh
❯ uv run --env-file .env python scripts/run_movie_q1.py
   reviewId
0   2655994
1   2610735
2   2519431
3   2617930
4   2607017
precision=1.00 recall=1.00
time=47.8s LLMStats(calls=20, prompt_tokens=1961, completion_tokens=1031, cost_usd=0.0007116)
```

## Q3 movie (no precision because this is a COUNT(*) query

```sh
positive_review_cnt
0                    6
predicted=6 gold=14 relative_error=0.57
time=0.1s LLMStats(calls=120, prompt_tokens=11119, completion_tokens=480, cost_usd=0.0013519)
```

## Q1 ecommerce

```sh
2026-12-17 17:59:43,188 - DEBUG - urllib3.connectionpool - Starting new HTTP connection (1): runner-aidm.dm.informatik.tu-darmstadt.de:8080
2026-12-17 17:59:50,044 - DEBUG - urllib3.connectionpool - http://runner-aidm.dm.informatik.tu-darmstadt.de:8080 "POST /chat_completions HTTP/1.1" 200 794
2026-12-17 17:59:50,046 - DEBUG - aidm_semantic_query.llm.client - LLMClient.complete: calls=20 prompt_tokens=5624 completion_tokens=80 cost_usd=0.000602
     id
0  5314
1  5303
2  5300
3  1623
4  5301
5  5299
6  1624
sample: gold rows + 13 random negatives (seed 0)
precision=1.00 recall=1.00 f1=1.00
time=152.2s LLMStats(calls=20, prompt_tokens=5624, completion_tokens=80, cost_usd=0.0006024000000000001)
```
