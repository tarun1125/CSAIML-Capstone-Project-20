# CLAUDE.md

Turns a plain-English question into a MongoDB (PyMongo) query, and measures which way of doing it works best. A query counts as correct only if running it returns the right rows (`README.md:384`).

**Read next:** `docs/PRODUCT.md` (who and why) · `docs/DESIGN.md` (how, and past decisions) · `docs/SECURITY.md` (risks) · `CANONICAL_ARTIFACTS.md` (which file holds which number).

**Where things live:** code `src/nl2mongo/` · demo and API service `apps/` · inputs `data/` · results `results/current`, `results/comparisons`, `results/old` (quote only `current`) · chart scripts `analysis/` · training settings and weights `fine_tuning/` · not kept working `archive/`. Ask `src/nl2mongo/paths.py` for a file's place; don't build paths by hand.

## Working rules (set by the owner)

1. **Never change a published result, the reference answers or the test questions** without the owner's approval. These files are listed under "Frozen files".
2. **Never merge, delete, deploy, spend money or rewrite history** without the owner's approval.
3. **Never show passwords or keys.** Do not print `atlas-credentials.env`, `azure.env` or `atlas-ro-uri.txt` (`.gitignore:1-5`).
4. **Measure before and after.** No number, no claim.
5. **Small changes, one purpose each.**

## Set up

Python 3.12 (`apps/service/Dockerfile:7`). Local model runs need an Apple Silicon Mac (`requirements.txt:76`).

- **To run the checks, on any Mac (Apple Silicon) or Linux machine:**

```bash
python3.12 -m venv .venv-verify
.venv-verify/bin/pip install --require-hashes --only-binary :all: -r requirements-verify.txt
```

- **For model runs, on the owner's Mac:** `source .venv/bin/activate`. `.venv` is not in git (`.gitignore:7`).
- **For any `python -m nl2mongo…` command:** run `export PYTHONPATH=src` first.
- **Do not use `pip install -r requirements.txt`.** It fails: `codebleu` and `tree-sitter` conflict (`requirements.txt:54-74`).

## Test

```bash
.venv-verify/bin/python scripts/verify.py     # everything, under a minute; no keys, database or paid service
```

Run it before every commit. Every pull request runs the same command (`.github/workflows/verify.yml`). What it checks and cannot check: `.claude/skills/verify/SKILL.md`. For the tests alone: `python -m pytest tests/ -q`.

## Run

| What | Command | Needs |
|---|---|---|
| Demo, saved examples | `streamlit run apps/demo/app.py` | nothing else (`apps/demo/README.md:42-44`) |
| Demo, live tab | same | MLX; Atlas only if you tick the box (`apps/demo/README.md:46-65`) |
| Public page and API together, on this computer | `.venv-verify/bin/python scripts/run_local.py` | `deploy.env`, a copy of `deploy.env.example` with real values |
| API service | `SERVICE_API_KEY=… uvicorn --app-dir apps service.app:app` | A model, Atlas, and Azure Search unless `RETRIEVER=faiss` (`apps/service/pipeline.py:209-239`). The model is Azure OpenAI, or Groq/Gemini with `GENERATOR=hosted` (`apps/service/app.py`). The Azure side was deleted (`docs/AZURE-PLAN.md:613-614`) |
| Demo, "RAG on Azure" tab | same | Its service is gone, but pressing Ask still runs the local model; Atlas only if you tick the box (`apps/demo/app.py:235-236`, `:279-281`) |
| Public page and service together | `docker compose --env-file deploy.env --profile quick up -d --build` | Docker, and a `deploy.env` filled in from `deploy.env.example` (`compose.yaml`) |
| Audit the scorer | `python -m nl2mongo.evaluation.audit_false_positives --csv <new file>` | nothing else |

## Before you run an experiment script

- **Put new runs in `results/new/`,** as "Reproducing a full run" in `README.md` shows. File names must be unique across `results/`: code finds a file by name.
- **Never run `src/nl2mongo/rag/build_split.py`.** It replaces the test set (`src/nl2mongo/rag/build_split.py:79-82`); only 66 of 304 questions would stay the same.
- **Never run `src/nl2mongo/evaluation/execute_gold.py`.** It overwrites the reference answers (`:10`, `:74`).
- **These also overwrite committed files:** `src/nl2mongo/evaluation/execute_queries.py` run directly (`:565-583`), `normalize.py` without two file names (`:14-15`), `src/nl2mongo/rag/build_prompts.py 10` (`:492-518`).
- **Always pass a new `--output results/new/…`** to generation scripts. The defaults resume from finished files (`src/nl2mongo/rag/generate_rag_mlx.py:81-104`).
- **Score a new RAG run with `src/nl2mongo/rag/score_rerank_arms.py <your_run>`,** after adding it to `ARMS`. Without a name it re-scores and overwrites every published run (`:58`). `src/nl2mongo/rag/score_rag.py` overwrites published files (`docs/AZURE-PLAN.md:282-287`).
- **`src/nl2mongo/fine_tuning/generate_predictions_23db.py` defaults to the old, weaker adapter** (`:91`). Pass `--adapter-path fine_tuning/adapters_23db_1000iter`. Those weights are not in git (`.gitignore:33`).
- **Keep `embed_utils` imported before `faiss`,** or Python can crash with no error (`src/nl2mongo/rag/build_prompts.py:57`).
- **Read `execution_accuracy`, not `status`.** `PASS` only means the query ran (`src/nl2mongo/evaluation/execute_queries.py:502`).

## Frozen files

- **Reference answers:** `data/questions/reference_queries.json`, `data/questions/gold_results.json`
- **Test questions:** `data/questions/rag_test.json`
- **Published results and their inputs:** every other committed file in `data/` and `results/`, except their `README.md`

`scripts/frozen.sha256` lists their hashes, and the checks fail if one changes. Run records (`*.manifest.json`) keep the paths they were written with; never edit them. `src/nl2mongo/moved_files.csv` maps old paths to new. **Never run `scripts/verify.py --write-frozen-list` to make a failure go away;** it needs the owner's approval.
