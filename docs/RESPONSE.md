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
