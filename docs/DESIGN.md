# Design

## How it fits together

```mermaid
graph LR
  Q[Question] --> E[Embed] --> R[Find 10 similar examples]
  R --> D[Pick the database] --> P[Build the prompt] --> G[Model writes a query]
  G --> N[Normalise] --> S[Safety check] --> X[Run on MongoDB]
  X --> C{Benchmark?}
  C -->|yes| M[Compare rows with the reference answer]
  C -->|no| A[Return rows]
```

| Step | Where | Notes |
|---|---|---|
| Embed | `src/nl2mongo/rag/embed_utils.py` | MiniLM; only the question text is embedded |
| Find examples | `src/nl2mongo/rag/retrievers.py:72-99` | Exact search with FAISS, or Azure AI Search |
| Pick the database | `src/nl2mongo/rag/build_prompts.py:378` | Vote of the 10 examples, or the closest one (`rank1`) |
| Build the prompt | `src/nl2mongo/rag/build_prompts.py:426` | Examples plus that database's full schema |
| Generate | `src/nl2mongo/rag/generate_rag_mlx.py`, `src/nl2mongo/rag/aoai_client.py:80` | Local Qwen 1.5B, or gpt-4o |
| Normalise | `normalize.py` | Turns Mongo-shell habits into valid Python |
| Safety check | `src/nl2mongo/evaluation/execute_queries.py:238` | See `docs/SECURITY.md` |
| Score | `src/nl2mongo/evaluation/execute_queries.py:396` | Compares rows, ignoring order and, as a fallback, column names (`:417-430`) |

The other two approaches skip retrieval. The baseline sees every schema at once (`generate_baseline_mlx.py`). The fine-tuned model uses a trained adapter (`src/nl2mongo/fine_tuning/generate_predictions_23db.py`).

**Three ways in:** the experiment scripts, the demo (`apps/demo/app.py`) and the API service (`apps/service/app.py`). The service imports the benchmark's own code rather than copying it. A test checks 40 prompts are byte-identical to the benchmark's (`tests/test_service.py:105-113`).

**Storage is files.** Steps hand JSON files to each other. Many results have a `.manifest.json` beside them saying how they were made (`run_manifest.py`). MongoDB Atlas holds the data being queried.

## Decisions already made

| Decision | Why | Source |
|---|---|---|
| Score by running queries | Text can look right and be wrong, or the reverse | `README.md:384-411` |
| One software stack (MLX) for all small-model runs | Mixing stacks once reversed the conclusion | `README.md:112-131` |
| Keep the test set fixed and only add to it | Results stay comparable; no overlap with the examples | `README.md:107-110` |
| Exact search, not approximate | Only 1,213 examples, so exact is cheap and removes a variable | `docs/AZURE-PLAN.md:217-219` |
| Benchmark default stays "vote"; the service uses "closest example" | The closest example scored higher (+6, one of them a random tie; 0 lost), but changing the default means regenerating published files. The write-up recommends switching (`docs/FINDING-rank1-vote.md:217`); this is still open | `docs/FINDING-rank1-vote.md:138-142`, `README.md:280-281`, `apps/service/pipeline.py:183` |
| Keep foreign-key notes in prompts | No measurable effect either way (142 vs 141) | `README.md:171-176` |
| Fine-tune for 1,000 steps, not 200 | 200 covered under one pass of the larger data: 73 → 103 correct | `README.md:425-439` |
| Group training schemas so look-alike databases are apart | The model mixed up their field names | `README.md:441-452` |
| Service uses gpt-4o | Largest gain measured: +55 cases | `docs/FINDING-azure-generator.md:148-152` |
| Azure Search in the service | Convenience, not accuracy: same examples as FAISS | `docs/FINDING-azure-retrieval.md:168-171` |
| Scale to zero when idle | Saves money; first request then takes about 35 seconds | `docs/AZURE-PLAN.md:572-575` |

**What limits accuracy now,** in the best setup (212 of 304): a wrong database almost always means a wrong answer (2 of 29 correct). But most remaining failures, 65 of 92, have the right database and a wrong query. Counted on 2026-12-25 from `results/current/rag_closest/rag_prompts_rank1_k10.json` and `results/current/gpt4o_closest/qwen_rag_aoai_gpt4o_rank1_k10_execution_results.json`.

## What not to add

- **Rerankers, hybrid search or vote weighting for accuracy.** The first two were tested and gave no reliable gain. Weighting was only simulated, and was no better than "closest example" (sources in `docs/PRODUCT.md`).
- **A second copy of prompt, cleaning, safety or scoring code.** Import the existing one (`apps/service/pipeline.py:6-9`).
- **Approximate search,** while the example pool is this small.
- **A tighter scorer without approval.** It would change every published number. Tests record its known gaps on purpose (`README.md:717-723`).
- **A `.length` rewrite in `normalize.py` for gpt-4o alone.** It would change every approach (`docs/FINDING-azure-generator.md:139-140`).
- **Two changes in one experiment.** Write the prediction first (`docs/EXPERIMENT-azure-retrieval.md:1-5`), change one thing (`README.md:508-509`), then compare case by case (`docs/AZURE-PLAN.md:289-290`).

## Things that will confuse you

- **RAG has three scores: 141, 142 and 143.** 142 is the published total. Its case file was overwritten, so some tables use the 141 run without foreign-key notes. 143 is the 142 run scored again, and paired tests use it (`CANONICAL_ARTIFACTS.md:50-60`, `docs/FINDING-rank1-vote.md:113-125`).
- **The same query can score differently twice.** Ties let MongoDB return either row: 1 case in 277 (`docs/FINDING-rank1-vote.md:78-98`).
- **Some reference answers are debatable.** 89.7% agree with Spider's original SQL; 43 of the 145 disagreements have no known cause (`README.md:300-319`).
- **389 pairs have no difficulty label,** 79 of them in the test set (`README.md:161-163` for the 79; count the empty `complexity` values in `data/questions/reference_queries.json` for the 389).
- **Some old files have current-looking names.** Trust the folder (`results/current`, `comparisons` or `old`), not the file name.
- **On a Mac, `faiss` can crash Python.** It and `torch` each load their own OpenMP library. The tests pass with `scikit-learn` 1.9.0 installed and crash without it, so `requirements-verify.in` pins it. Why that version helps is UNKNOWN.
- **Some docs are out of date.** `docs/AZURE-PLAN.md:3` says phases 0–2 are done; `:611-614` says everything is done and deleted. `README.md:717` says 47 tests; that file now has 57. Code comments cite `docs/BACKLOG.md`, which is not in the repo.

## UNKNOWN

- Which script made the current test split. Git history shows all 61 earlier test questions were kept when it grew to 304 (commits `b98d62e`, `0c9707d`), but the committed script gives a different split (`src/nl2mongo/rag/build_split.py:55-60`).
- Whether the published small-model scores still reproduce today. They were recounted from saved files on 2026-12-25, not re-run.
- Whether the Atlas data still matches what was scored.
- Whether the service can handle load. No load test is in the repo.
