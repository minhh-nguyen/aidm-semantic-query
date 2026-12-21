# Scripts

One-off, runnable utilities that are **not** imported by the package: data
migrations, index rebuilds, ad-hoc experiments.

Benchmark queries are not here: they live in `benchmark/` at the repository root.

Run them with:

```bash
uv run --env-file .env python scripts/<script>.py
```

Keep importable business logic in `src/aidm_semantic_query/` and make scripts
thin wrappers around it.
