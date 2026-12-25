# CLAUDE.md

Turns a plain-English question into a MongoDB (PyMongo) query, and measures which way of doing it works best. A query counts as correct only if running it returns the right rows (`README.md:347`).

**Read next:** `docs/PRODUCT.md` (who and why) · `docs/DESIGN.md` (how, and past decisions) · `docs/SECURITY.md` (risks) · `CANONICAL_ARTIFACTS.md` (which file holds which number).

## Working rules (set by the owner)

1. **Never change a published result, the reference answers or the test questions** without the owner's approval. These files are listed under "Frozen files".
2. **Never merge, delete, deploy, spend money or rewrite history** without the owner's approval.
3. **Never show passwords or keys.** Do not print `atlas-credentials.env`, `azure.env` or `atlas-ro-uri.txt` (`.gitignore:1-5`).
4. **Measure before and after.** No number, no claim.
5. **Small changes, one purpose each.**

## Set up

Python 3.12 (`service/Dockerfile:7`). Local model runs need an Apple Silicon Mac (`requirements.txt:76`).

- **On the owner's Mac:** `source .venv/bin/activate`. This works. `.venv` is not in git (`.gitignore:7`).
- **Anywhere else, there is no committed recipe that fully works** (checked 2026-12-25). `pip install -r requirements.txt` fails: `codebleu` and `tree-sitter` conflict (`requirements.txt:54-74`), and `fastapi` and `httpx`, which `tests/test_service.py` needs, are not listed. The closest route:

```bash
grep -v '^codebleu' requirements.txt > "${TMPDIR:-/tmp}/reqs.txt"
pip install torch==2.13.0 fastapi httpx -r "${TMPDIR:-/tmp}/reqs.txt"
pip install --no-deps codebleu==0.7.0
```

With that route `tests/test_retrievers.py` crashes inside faiss; the other four test files pass. Installing the exact versions from `pip freeze` of the owner's `.venv` passes everything. Root cause: UNKNOWN.

## Test

```bash
python -m pytest tests/ -q     # 202 passed, 2026-12-25; no network, database or model needed
```

There is no CI, so run this yourself before every commit.

## Run

| What | Command | Needs |
|---|---|---|
| Demo, saved examples | `streamlit run demo_ui/app.py` | nothing else (`demo_ui/README.md:42-44`) |
| Demo, live tab | same | MLX; Atlas only if you tick the box (`demo_ui/README.md:46-65`) |
| API service | `SERVICE_API_KEY=… uvicorn service.app:app` | Azure OpenAI, Atlas, and Azure Search unless `RETRIEVER=faiss` (`service/pipeline.py:159-190`). The Azure side was deleted (`docs/AZURE-PLAN.md:613-614`) |
| Demo, "RAG on Azure" tab | same | Its service is gone, but pressing Ask still runs the local model and queries Atlas by default (`demo_ui/app.py:236-237`, `:280-282`) |
| Audit the scorer | `python evaluation/audit_false_positives.py --csv <new file>` | nothing else |

## Before you run an experiment script

- **Do not follow "Reproducing a full run" in `README.md:706` as written.** Its default paths are committed result files.
- **Never run `rag/build_split.py`.** It replaces the test set (`rag/build_split.py:83-86`); only 66 of 304 questions would stay the same.
- **Never run `evaluation/execute_gold.py`.** It overwrites the reference answers (`:12`, `:76`).
- **These also overwrite committed files:** `evaluation/execute_queries.py` run directly (`:552-570`), `normalize.py` without two file names (`:14-15`), `rag/build_prompts.py 10` (`:559-585`).
- **Always pass a new `--output`** to generation scripts. The defaults resume from finished files (`rag/generate_rag_mlx.py:84-107`).
- **Score a new RAG run with `rag/score_rerank_arms.py <your_run>`,** after adding it to `ARMS`. Without a name it re-scores and overwrites every published run (`:63`). `rag/score_rag.py` overwrites published files (`docs/AZURE-PLAN.md:282-287`).
- **`fine_tuning/generate_predictions_23db.py` defaults to the old, weaker adapter** (`:93`). Pass `--adapter-path fine_tuning/adapters_23db_1000iter`. Those weights are not in git (`.gitignore:33`).
- **Keep `embed_utils` imported before `faiss`,** or Python can crash with no error (`rag/build_prompts.py:57`).
- **Read `execution_accuracy`, not `status`.** `PASS` only means the query ran (`evaluation/execute_queries.py:490`).

## Frozen files

- **Reference answers:** `data/reference_queries.json`, `data/gold_results.json`
- **Test questions:** `rag/data/rag_test.json`
- **Published results and their inputs:** every committed file in `data/`, `rag/data/`, `results/`, `outputs/`, `rag/outputs/`, `fine_tuning/outputs/`, `fine_tuning/data/` and `fine_tuning/data_23db/`, plus `rag/schema_cards.json`
