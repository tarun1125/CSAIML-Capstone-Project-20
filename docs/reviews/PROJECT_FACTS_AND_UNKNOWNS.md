# Project Facts and Unknowns

> **Paths on this page are from before the December 2026 move.** `src/nl2mongo/moved_files.csv` lists the new places of data and result files. To see the code as it was described, open commit `385762d`.

**Review date:** 2026-12-09  
**Evidence basis:** checked-in source, tests and recorded artifacts. No tests, model calls, database queries, deployment commands or live cloud checks were run for this review. No personal contribution is attributed.

## Confirmed Facts

- The repository implements research experiments for natural-language-to-PyMongo query generation, plus a Streamlit demo and FastAPI RAG service. Evidence: `README.md`; `demo_ui/app.py`; `service/app.py`.
- The main model comparison paths are a full-schema zero-shot Qwen2.5-Coder baseline (`generate_baseline_mlx.py`), an example-retrieval RAG arm (`rag/`), and LoRA fine-tuning/generation (`fine_tuning/`).
- Local Qwen generation and LoRA use MLX-LM; the model identifier in current generation scripts is `mlx-community/Qwen2.5-Coder-1.5B-Instruct-bf16`. Hosted generation is separately implemented through Azure OpenAI (`rag/aoai_client.py`).
- RAG embeds question text using `sentence-transformers/all-MiniLM-L6-v2`, mean-pools, L2-normalizes, and indexes with FAISS `IndexFlatIP`; an Azure AI Search adapter provides vector, hybrid and semantic modes (`rag/embed_utils.py`, `rag/build_retrieval_index.py`, `rag/retrievers.py`).
- The prompt contains retrieved example question/query pairs and schema material for a selected database; optional FK annotations and special numeric-string notes are rendered by `rag/build_prompts.py`.
- The checked-in reference corpus has 1,517 cases and the current RAG held-out set has 304 entries by artifact inspection. `rag/build_split.py` stratifies by database and asserts ID disjointness when building a split.
- Generated expressions are normalized and checked by a custom AST policy before evaluation. Dangerous Mongo stages/operators, unsupported methods/names, private/cross-database attributes and selected expensive Python operators are blocked (`normalize.py`, `evaluation/execute_queries.py`).
- The offline evaluator compares executed results with stored gold outputs; it is not based solely on generated query text. Result matching ignores list row order and includes a key-tolerant fallback (`evaluation/execute_queries.py:315-390`).
- MongoDB Atlas is an external query target. File-based JSON/JSONL/CSV/FAISS/manifests and adapter files are the repository’s experiment artifacts; no application-owned SQL database or migrations were found.
- The FastAPI service defines `GET /healthz` and `POST /query`; query calls require an API key and enforce configured question length and per-process fixed-window request limits. Optional execution returns a capped row set (`service/app.py`, `service/pipeline.py`).
- The FastAPI service constructs the RAG pipeline once in lifespan, and dependency-injects the embedder, retriever, generator and Mongo client into `RagPipeline` (`service/app.py:93-104`, `service/pipeline.py:97-110,159-190`).
- The Streamlit demo supports curated stored examples, local live generation, and optional Atlas execution. Curated mode avoids live model/database calls; Atlas execution is opt-in (`demo_ui/app.py`).
- Five pytest files cover scoring, safety, retrievers, retrieval metrics and service behavior. They were inspected but not run.
- `service/Dockerfile` and Azure CLI deploy/pause/resume scripts exist. Checked-in Azure smoke/cold-start/App Insights exports and `docs/AZURE-PLAN.md` record an earlier deployment and later teardown.
- There were pre-existing workspace edits to `docs/GUIDE.html`, `docs/STUDY-GUIDE.md`, and `docs/interview-prep.html`. They were not modified by this analysis.

## Evidence-Backed Implementation Details

| Area | Evidence |
|---|---|
| Retriever interface and score semantics | `rag/retrievers.py:59-71,74-101,135-209` |
| Prompt assembly and DB policy | `rag/build_prompts.py:379-440,486-540` |
| Azure OpenAI settings, auth, generation | `rag/aoai_client.py:22-103` |
| Offline query guard and result comparison | `evaluation/execute_queries.py:101-230,253-308,350-390` |
| Service request authentication and rate limiter | `service/app.py:42-65,85-134` |
| Service execution, DB allowlist and row cap | `service/pipeline.py:67-79,97-156` |
| Shared Atlas connection configuration | `atlas_env.py:37-109` |
| Fine-tuning batch/manifest design | `fine_tuning/prepare_data_23db.py:83-168,179-321`; `fine_tuning/generate_predictions_23db.py:69-159` |
| Unit-level test coverage | `tests/test_scoring.py`, `tests/test_query_safety.py`, `tests/test_retrievers.py`, `tests/test_metrics_retrieval.py`, `tests/test_service.py` |

## Configured but Unverified Behavior

- Runtime uses environment variables for model/retriever/limits/auth and ignored local environment files as a fallback. **Configured path exists; current secret values and cloud configuration were not read or verified.**
- Azure Search supports key-based or Entra authentication in source. Current role assignments and service/index availability are **Unknown — requires confirmation**.
- Azure OpenAI uses configured endpoint/deployment and either API key or Entra token. Current deployment and quota are **Unknown — requires confirmation**.
- Atlas URI can come from `MONGODB_URI` or local credential file. Current cluster, credentials, role, IP allowlist and data state are **Unknown — requires confirmation**.
- `APPLICATIONINSIGHTS_CONNECTION_STRING` enables tracing in source. Current telemetry ingestion and alert configuration are **Unknown — requires confirmation**.
- Historical deployment scripts configure Azure resources and ingress. The plan records that resources were later deleted. Current infrastructure is **Unknown — requires confirmation**.
- The service’s default retriever is Azure vector and DB policy is rank-1 in code defaults. An operator can override these environment settings; a live process configuration was not inspected.

## Inferred Architecture (Explicitly Labeled)

- **Inferred from code layout:** the repository is a research/experiment pipeline rather than a conventional packaged backend product. Most runs are separate CLI scripts that exchange files.
- **Inferred from dependency wiring:** the FastAPI service is a single-process modular application with one synchronous request path through embedding, retrieval, generation and optional execution. It is not microservices/event-driven.
- **Inferred from artifacts:** Azure deployment and measurement occurred historically, followed by a documented teardown. Exact dates and details in project docs are recorded claims; current external state is not established.
- **Inferred from service limits:** row caps, API-key auth and fixed-window rate limiting target a controlled demonstration/low-volume service. No checked-in load test establishes scale capacity.

## Missing Information — Unknown, Requires Confirmation

- Personal ownership/contribution by any developer.
- Current Azure resource state, endpoint, active revision, identity permissions, cost status and secret rotation.
- Current MongoDB Atlas state, grants, indexes, data freshness, backups and network access.
- Real user count, traffic distribution, SLAs, availability targets, tenancy, retention/privacy requirements and cost constraints.
- Model/data licensing and redistribution rights for each bundled corpus/artifact.
- Whether all result files correspond to current source and which results are current beyond the canonical artifact index.
- Full provenance of reference cases, validation process, and independent audit of all gold labels.
- Prompt-token overflow behavior, full API contract guarantees and reverse-proxy header sanitation.
- Search SDK explicit timeout/retry configuration and measured behavior under dependency outages.
- Full target Mongo schema/index/transaction/consistency details.
- CI pipeline, coverage percentage, production alerting and rollback ownership; none was found in tracked source inventory.
- Whether any important project behavior is implemented only in the notebooks, report, presentation, or external systems that were not inspected.

## Claims That Must Not Yet Be Made in a Resume

Do not make these statements until the matching evidence is independently confirmed and personal contribution is established:

- Claiming personal ownership of all repository components or any specific component based only on its presence in the repo.
- Claiming the service is currently live, production-ready, continuously available, or actively serving traffic. The repo records a prior deployment and teardown.
- Claiming current cloud resources, identity controls, IP restrictions, secrets or a read-only Atlas account are configured and active.
- Claiming production scale, multi-tenancy, high availability, horizontal scalability, disaster recovery, or an SLO; the repo does not establish these.
- Claiming the custom AST checker is a complete sandbox or that application-layer checks alone guarantee read-only access.
- Claiming a general-purpose autonomous agent, tool-using agent, agent memory, planner or human approval workflow; the inspected flow is deterministic RAG plus one model call.
- Claiming a live feedback/evaluation loop, calibrated confidence, automatic prompt-injection protection, or guaranteed deterministic model output.
- Claiming all target databases/schema/indexes are modeled, complete, current or enforced by database migrations.
- Claiming the historical benchmark numbers are reproduced under current code/runtime or generalize beyond this test corpus.
- Claiming retrieval metric improvements necessarily improved end-to-end correctness.
- Claiming any personal metric or quantified impact without verifying its source artifact, current/canonical status and ownership.

## Review Boundary

Analysis followed source paths for dataset splitting, embedding/indexing, prompt construction, generation, fine-tuning, query normalization/safety/scoring, service, demo, tests and deployment artifacts. It did not run tests, call models, access Atlas/Azure, inspect credential values, or review document/presentation/notebook contents as implementation evidence. See [ENGINEERING_DOSSIER.md](ENGINEERING_DOSSIER.md) for architecture, workflows, diagrams, trade-offs, questions and detailed references.
