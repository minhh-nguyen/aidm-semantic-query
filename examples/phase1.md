# Movie

## Q1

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

## Q3 (no precision because this is a COUNT(*) query

```sh
positive_review_cnt
0                    6
predicted=6 gold=14 relative_error=0.57
time=0.1s LLMStats(calls=120, prompt_tokens=11119, completion_tokens=480, cost_usd=0.0013519)
```

# Ecommerce

## Q1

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

## Q3

```sh
aidm-semantic-query on  main [!?⇡] is 📦 v0.1.0 via 🐍 v3.15.2 took 21s
❯ uv run --env-file .env python scripts/ecomm/q3_ecomm.py
sample: 5 brands x 4 rows (seed 0)
ari=1.00
       id                   category
0   46079                     ADIDAS
1    5799                     ADIDAS
2   46409                     ADIDAS
3    4804                     ADIDAS
4   53092                   FABINDIA
5   46013                   FABINDIA
6   30696                   FABINDIA
7   34920                   FABINDIA
8   14342                       NIKE
9    6696                       NIKE
10  31211                       NIKE
11  44230                       NIKE
12   7844                       PUMA
13   3622                       PUMA
14  29233                       PUMA
15  16986                       PUMA
16  20828  UNITED COLORS OF BENETTON
17  43299  UNITED COLORS OF BENETTON
18  11429  UNITED COLORS OF BENETTON
19  19969  UNITED COLORS OF BENETTON
time=0.0s LLMStats(calls=20, prompt_tokens=6226, completion_tokens=196, cost_usd=0.0007206000000000001)
```

# Animals

## Q1

- First try

```sh
❯ uv run --env-file .env python -m scripts.animals.q1
   count
0      9
predicted=9 gold=11 relative_error=0.18
time=304.7s LLMStats(calls=200, prompt_tokens=228936, completion_tokens=5431, cost_usd=0.031120640000000012)
```
