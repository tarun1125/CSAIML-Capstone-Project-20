# Engineering Dossier — NL to MongoDB Query Generation

> **Paths on this page are from before the December 2026 move.** `src/nl2mongo/moved_files.csv` lists the new places of data and result files. To see the code as it was described, open commit `385762d`.

**Scope and evidence standard.** This dossier describes the checked-in project as inspected on 2026-12-09. “Verified from source” means the behavior is directly visible in code or repository artifacts; it does not mean the application was run during this review. Tests, cloud resources, service credentials, and live database state were not exercised. Repository documentation and recorded outputs are identified as such, not treated as proof of current external state. No source code or existing documents were modified for this analysis.

For function-by-function control paths, configuration behavior, edge cases and component inspection status, see the companion [Component-Level Implementation Trace](COMPONENT_IMPLEMENTATION_TRACE.md).

## 1. Executive Summary

This repository is an experimental research and demonstration project for generating PyMongo query expressions from natural-language questions over Spider-derived MongoDB datasets. It compares three arms: a zero-shot Qwen2.5-Coder baseline with a broad schema prompt; retrieval-augmented generation (RAG), which finds similar question/query examples and includes a selected database schema; and a LoRA-adapted Qwen model. Generated queries are normalized, checked against an AST policy, executed against MongoDB in evaluation/service paths, and scored by comparing returned data with stored gold results.

The repository is primarily a Python offline experimentation codebase, with two user-facing surfaces: a Streamlit demonstration and a FastAPI RAG service. The system is not a microservice fleet. It has no event broker or application-owned relational database. Persistence is file-based for datasets, prompts, manifests, model outputs, adapters, and metrics; MongoDB Atlas is an external query target. FAISS and Azure AI Search are alternative retrieval backends. MLX-LM runs local Apple Silicon generation/training, while an Azure OpenAI client is implemented for hosted generation.

The checked-in source provides a comparatively strong offline execution guard and a fail-closed database allowlist in the FastAPI path. These are defenses around `eval()` of model output, not a general-purpose Python sandbox. The Streamlit demo’s live execution is a separate opt-in path and accepts a user-entered database name that is checked against the project database allowlist. The FastAPI service adds API-key auth, question length and in-process fixed-window limits, row caps, hashes instead of question text in request logs, and optional Application Insights spans.

**External deployment state is not current evidence.** `docs/AZURE-PLAN.md` and result exports record a live Azure deployment and later teardown. Source and captured results establish that deployment and smoke measurement were recorded, but current Azure resources, credentials, service availability, and database access are **Unknown — requires confirmation**. The dossier does not repeat endpoint values or secrets.

## 2. Repository and Technology Inventory

### 2.1 Project and purpose

- **Project name:** `CSAIML-Capstone-Project-20` (repository directory and documentation title).
- **Apparent purpose:** experimentally compare natural-language-to-PyMongo query generation strategies using held-out examples and result execution, then provide a defense/demo surface. Evidence: `README.md`; `data/reference_queries.json`; `rag/build_split.py:44-89`; `evaluation/execute_queries.py:350-390`.
- **Users:** a researcher/developer running dataset/model experiments and a demo operator. No production end-user roles, tenant model, or identity directory are represented in application code. The hosted client is a caller holding an API key (`service/app.py:117-134`).
- **External systems:** MongoDB Atlas; Hugging Face model/tokenizer downloads; optionally Azure AI Search, Azure OpenAI, Microsoft Entra ID, Application Insights, Azure Container Apps/Container Registry/Key Vault/NAT Gateway as described in source and recorded deployment documentation. The existence and present state of cloud resources are not established here.

### 2.2 Technology inventory

| Technology | Evidence of active use | Notes |
|---|---|---|
| Python | Repository source, scripts, notebooks | Main implementation language. |
| PyMongo/BSON | `atlas_env.py:31-109`; `evaluation/execute_queries.py`; `service/pipeline.py` | Connects to Atlas; results handle ObjectId/date. |
| PyTorch + Transformers | `rag/embed_utils.py:17-57`; `rag/rerank.py`; historical notebooks | MiniLM embedder and optional cross-encoder; not the hosted generator in the Azure service. |
| FAISS CPU | `rag/build_retrieval_index.py:47-73`; `rag/retrievers.py:74-101` | Flat inner-product index over L2-normalized vectors. |
| MLX-LM | `generate_baseline_mlx.py`; `rag/generate_rag_mlx.py`; `fine_tuning/*` | Local Qwen inference and LoRA training on Apple Silicon. |
| FastAPI, Pydantic, Uvicorn | `service/app.py`; `service/Dockerfile` | JSON API `/healthz`, `/query`. |
| Streamlit | `demo_ui/app.py` | Curated, live local MLX, and optional Atlas execution modes. |
| Azure SDKs / OpenAI SDK | `rag/retrievers.py:104-209`; `rag/aoai_client.py:29-103`; service wiring | Conditional hosted paths. A dependency listing alone does not imply every deployment arm uses them. |
| scikit-learn | `rag/build_split.py`; `fine_tuning/prepare_data*.py` | Stratified dataset splitting. |
| pandas, Matplotlib, CodeBLEU, BERTScore | analysis/visualization scripts and output CSVs | Supporting metrics/plots; not online request dependencies. |
| SQLite | `sqlite_to_mongo.py`; `evaluation/crosscheck_sql_gold.py` | Conversion and independent Spider SQL/gold cross-check paths, not the online service store. |
| Docker | `service/Dockerfile` | Image recipe exists; no Kubernetes or IaC manifest was found in tracked file inventory. |

`requirements.txt` is a broad research environment and includes optional/historical dependencies. `service/requirements.txt` is a narrower runtime set. Actual imports and code paths above establish use; dependency declarations alone do not.

### 2.3 Component inventory and repository map

| Path | Purpose / status |
|---|---|
| `data/` | Reference NL/query pairs, baselines, gold results, model outputs and execution results. |
| `database/mongodb/` | Local JSON dumps for a subset of Mongo databases; schema discovery reads these. |
| `database/sqlite/` | Local SQLite source data for a small subset; not a complete SQL mirror in the checked-in tree. |
| `rag/` | Retrieval, schema-card construction, prompt building, reranking, generation, scoring, retrieval evaluation, vote analyses, and many run artifacts. |
| `fine_tuning/` | Training data preparation, LoRA configs/adapters, generation, scoring and run artifacts. |
| `evaluation/` | Query AST policy, Mongo execution/scoring, SQL-vs-gold cross-check, false-positive auditing. |
| `service/` | FastAPI app, injected RAG pipeline, smoke/cold-start client, Docker image recipe. |
| `demo_ui/` | Streamlit curated/live demo, local inference and optional Atlas execution. |
| `infra/` | Azure deployment/pause/resume shell scripts. They are operational scripts, not evidence that resources currently exist. |
| `results/`, `outputs/`, `rag/outputs/`, `fine_tuning/outputs/` | Recorded result files, manifests, figures and redacted exports. Results describe runs and may be superseded. |
| `docs/`, root Markdown | Project narrative, experiment plans/findings, study materials, canonical artifact index. Documentation can be stale; source takes precedence. |
| `.ipynb` files | Earlier/interactive experiment surfaces; code-cell headers were statically inventoried but cells were not executed. |
| `capstone_report.docx`, `capstone_presentation.pptx` | Present in repository; contents were not used as implementation evidence. |
| `_to_delete/`, `__pycache__/`, `.pytest_cache/` | Temporary/compiled artifacts present in workspace; not runtime architecture. |

### 2.4 Entrypoints and startup

- **Offline baseline:** `python generate_baseline_mlx.py`; loads Qwen via MLX-LM, builds full-schema prompt, saves per-case checkpoints and a manifest.
- **RAG preparation:** `python rag/build_split.py`, `python rag/build_retrieval_index.py`, `python rag/build_prompts.py [K] [options]`, followed by `python rag/generate_rag_mlx.py` or `python rag/generate_rag_aoai.py`; see each module’s `main()` and `rag/build_prompts.py:443-596`.
- **Fine-tune:** prepare train/valid files with `fine_tuning/prepare_data_23db.py`; MLX-LM training command is documented in the config/script; generate with `fine_tuning/generate_predictions_23db.py`.
- **Scoring:** `evaluation/execute_queries.py`, `rag/score_rag.py`, `fine_tuning/score_finetuned_23db.py`, and analysis scripts.
- **Streamlit:** `streamlit run demo_ui/app.py` (`demo_ui/app.py:5-23, 294-319`).
- **Service:** `uvicorn service.app:app --host 0.0.0.0 --port 8000`; Docker command runs one worker (`service/Dockerfile:31`). API startup requires `SERVICE_API_KEY`; pipeline construction is lazy in FastAPI lifespan (`service/app.py:85-104, 139-149`).
- **Configuration:** process environment takes precedence over ignored local env files in `atlas_env.py:80-105`, `rag/retrievers.py:104-132`, and `rag/aoai_client.py:29-46`. Secret values were not read or copied into this dossier.

## 3. Functional Requirements (Observed)

1. Accept natural-language questions associated with a MongoDB database/query task.
2. Generate candidate PyMongo expressions using baseline, RAG, and fine-tuned model arms.
3. Use a hand-verified query corpus and held-out split; record prompts, predictions and run provenance.
4. Execute generated expressions under a constrained read-oriented policy and compare outputs to gold results.
5. Evaluate retrieval separately from end-to-end query correctness, and compare experimental arms.
6. Demonstrate curated results and optionally run local inference / live Atlas execution.
7. Serve a RAG-based query-generation path over HTTP, with optional query execution and bounded rows.

The source does not define SLAs, multi-tenant requirements, user account lifecycle, product billing, privacy retention policy, or production support commitments. Those are **Unknown — requires confirmation**.

## 4. High-Level Design

### 4.1 Architectural classification

The project is a **research repository with script-oriented offline pipelines plus two application surfaces**, not a distributed microservice architecture. Components are Python modules invoked in-process or as separate command-line runs. The FastAPI service is a single deployable process that imports the same RAG, generation, normalization, and safety functions. Azure Search/OpenAI and Atlas are network dependencies. There is no broker, internal RPC mesh, or event-driven workflow visible in tracked source.

There is some modularity by experiment boundary (retriever protocol, prompt builder, shared query guard, generator client), but imports sometimes modify `sys.path` and modules are not packaged as a conventional installable library. The service intentionally injects `embed`, `retriever`, `generate`, and Mongo client for unit testing (`service/pipeline.py:97-110`).

### 4.2 System context diagram

```mermaid
flowchart LR
  Researcher[Researcher / experiment operator] -->|CLI, notebooks| Repo[Python experiment repository]
  DemoUser[Demo user] -->|Streamlit UI| Demo[demo_ui]
  ApiCaller[HTTP API caller with API key] -->|HTTPS JSON| API[FastAPI RAG service]
  Repo -->|read/write files| Artifacts[(JSON, JSONL, FAISS, CSV, manifests, adapters)]
  Demo -->|local inference| MLX[MLX-LM Qwen]
  Demo -->|optional read query| Atlas[(MongoDB Atlas)]
  API --> Embed[MiniLM embeddings]
  Embed --> Search[FAISS or Azure AI Search]
  API --> AOAI[Azure OpenAI deployment]
  API -->|guarded query execution| Atlas
  Repo -->|load/train| HF[Hugging Face model artifacts]
  Repo -->|queries / gold execution| Atlas
  API -. optional traces .-> Insights[Application Insights]
```

The diagram shows implemented integration points. Which external resources still exist and which identities or credentials are available today are **Unknown — requires confirmation**.

### 4.3 Container/component architecture

```mermaid
flowchart TB
  subgraph Offline[Offline research and evaluation]
    Ref[(reference_queries.json)] --> Split[build_split.py]
    Split --> Pool[(few-shot pool)]
    Split --> Holdout[(rag_test.json)]
    Pool --> EmbedBuild[embed_utils + build_retrieval_index]
    EmbedBuild --> Index[(FAISS index + row metadata)]
    Holdout --> PromptBuilder[build_prompts.py]
    Index --> PromptBuilder
    Cards[schema_cards.py + local Mongo JSON dumps] --> PromptBuilder
    PromptBuilder --> PromptFiles[(prompt JSON + manifest)]
    PromptFiles --> Qwen[MLX-LM RAG generator]
    PromptFiles --> Hosted[Azure OpenAI batch generator]
    Pool --> TrainPrep[prepare_data_23db.py]
    TrainPrep --> Train[MLX-LM LoRA training]
    Train --> Adapter[(LoRA adapter files)]
    Holdout --> Baseline[MLX-LM full-schema baseline]
    Holdout --> FTGen[Fine-tuned generator]
    Qwen --> Score[evaluation execute / score]
    Hosted --> Score
    Baseline --> Score
    FTGen --> Score
    Score --> Atlas[(MongoDB Atlas)]
    Score --> ResultFiles[(results, scores, manifests)]
  end
  subgraph HostedService[FastAPI service process]
    Caller[HTTP caller] --> App[FastAPI auth, limit, schema]
    App --> Pipeline[RagPipeline]
    Pipeline --> E[MiniLM embedder]
    E --> R[Azure AI Search or FAISS]
    R --> P[prompt builder + rank-1/vote]
    P --> G[Azure OpenAI client]
    G --> N[normalize + AST safety guard]
    N --> M[Atlas read execution, max rows]
    M --> Out[JSON response + stage timings]
    Pipeline -. optional .-> AI[Application Insights tracer]
  end
```

### 4.4 Data flow

1. `data/reference_queries.json` is partitioned into pool and test files (`rag/build_split.py:51-89`). The checked-in artifacts report 1,517 reference pairs and a 304-case held-out set; treat this as repository corpus size, not a statement about upstream dataset licensing/provenance.
2. Pool questions are embedded by mean pooling `sentence-transformers/all-MiniLM-L6-v2`, L2 normalized, stored in a flat FAISS index, and aligned by row with `fewshot_metadata.json` (`rag/embed_utils.py:21-57`, `rag/build_retrieval_index.py:43-73`).
3. Each test question is embedded, top-K neighbors are retrieved, and a DB decision is made (`rank1` or majority vote). The prompt contains examples, selected DB schema and optional FK/type caveats (`rag/build_prompts.py:486-540`).
4. A generator creates a PyMongo expression. MLX output is checkpointed after each case; hosted output uses Azure OpenAI with temperature 0, seed 42, max 300 tokens (`rag/generate_rag_mlx.py:187-313`; `rag/aoai_client.py:22-103`).
5. Outputs are normalized, AST-checked, executed against the selected Atlas database, materialized and compared with stored gold results (`normalize.py:82-123`; `evaluation/execute_queries.py:197-230, 253-308, 350-390`).
6. Aggregate score tables, detailed per-case results, manifests and plots remain file artifacts; there is no application result database.

### 4.5 Component responsibilities, inputs, outputs and failure behavior

| Component | Why / responsibility | Receives → produces | Dependencies and failure behavior |
|---|---|---|---|
| Dataset split/index (`rag/build_split.py`, `build_retrieval_index.py`) | Build reproducible RAG corpus and held-out test | reference JSON → pool/test, index, metadata | Files, scikit-learn, model download, FAISS. Split can fail on invalid/rare strata; index rebuild can fail on missing model/dependencies. |
| Schema cards (`rag/schema_cards.py`) | Derive collection/field/type prompt schema from local dumps and add FK annotations | JSON dump files → schema cards | Missing dump root yields empty schema map with warning; service refuses if no cards (`service/pipeline.py:103-107`). FK map is hand-maintained and only covers original six according to source comments. |
| Retriever (`rag/retrievers.py`) | Return rank-ordered metadata row IDs with scores | question + vector + K → rows/scores | FAISS local index or Azure Search. Azure requires settings/auth; mismatched hit count raises; service request propagates dependency errors except Atlas execution failures. |
| Prompt builder (`rag/build_prompts.py`) | Turn neighbors and predicted DB into one shared prompt | neighbors, DB, cards → system prompt | Static prompt templates and schema cards. Incorrect DB prediction supplies wrong schema; prompt size grows with K/schema. |
| Generators | Produce query text | system/user messages → raw/clean query + optional tokens | MLX model/adapter or Azure OpenAI. Timeouts/provider errors can fail batch/service request. MLX generators checkpoint batch progress. |
| AST guard/normalizer | Convert common Mongo shell dialect and reject disallowed expressions | model text → normalized expression or rejection reason | Python parser; unknown syntax rejected. It is an application-level allowlist, not OS isolation. |
| Atlas executor/scorer | Run read query and compare output to gold | query, DB handle, gold result → rows/status/correctness | Atlas/network and credentials. Offline run can fail per-case; service catches query exceptions and returns `error` in an otherwise successful API response. |
| FastAPI API | Authenticate and bound requests, wire pipeline once, return answer | JSON question/execute + API key → Answer JSON | Azure Search, model, Atlas. API-key/auth/length/limit errors are HTTP errors; pipeline construction errors prevent readiness; generation/retrieval exceptions can propagate as server errors. |
| Streamlit demo | Present curated examples or execute local model paths | user selection/question → rendered results | Curated mode avoids runtime model/network; live mode needs local MLX/index; optional Atlas path catches exceptions and renders failure. |

### 4.6 Authentication, authorization and configuration boundaries

- FastAPI `/query` requires `x-api-key`, compared with `hmac.compare_digest` (`service/app.py:87-89, 117-122`). `/healthz` has no API-key check (`:106-115`).
- The service restricts its chosen DB to the set of loaded schema cards (`service/pipeline.py:103-107, 137-139`); Atlas credentials determine actual server-side authority. The code cannot prove the current Atlas principal is read-only.
- Local scripts resolve `MONGODB_URI` from process environment first, then `atlas-credentials.env`; Azure deployment docs say a different read-only URI arrives from a secret reference. Credential values are intentionally omitted.
- Azure Search selects a query key or `DefaultAzureCredential` according to available settings (`rag/retrievers.py:159-176`). Azure OpenAI similarly supports API key or Entra credentials (`rag/aoai_client.py:49-82`). Current cloud role assignments are not verified.
- No end-user identity, role system, tenant isolation, or database-level authorization in application logic is established beyond DB allowlists and API key.

### 4.7 Background work and deployment

There are no scheduled jobs, queue workers, event handlers, or async task pipeline. Batch work is synchronous command-line processing with a checkpoint file after each generated item. FastAPI routes are synchronous `def` handlers; FastAPI runs them in its threadpool. Application lifespan constructs the pipeline once.

`service/Dockerfile` defines a Python 3.12 slim image, installs CPU Torch separately, installs the service dependency list, downloads the embedder at build time, and runs Uvicorn with one worker. `infra/deploy.sh`, `pause.sh`, and `resume.sh` encode Azure CLI operations. `docs/AZURE-PLAN.md` records deployment measurements and teardown. No Kubernetes manifests or Terraform/Bicep source were observed. The actual historical deployment is supported by checked-in smoke/cold-start/App Insights exports, while current deployment status is **Unknown — requires confirmation**.

### 4.8 Notebook and legacy surfaces

Static inspection of code-cell headers shows `mongodb_nl_to_sql_1.ipynb` and `rag/mongodb_nl_to_sql_rag.ipynb` are Colab-style historical experiments with in-notebook package installs and model/data analysis; they are not imported by the FastAPI service. `fine_tuning/visualize_results.ipynb` and `visualize_cross_arm_comparison.ipynb` are analysis/plotting notebooks over saved result files. These document earlier experiment generations and dependency choices, but there is no evidence they are current serving entrypoints. Notebook cells were not executed, and their full cell-by-cell logic is outside the source trace summarized here.

## 5. End-to-End Execution Flows

### 5.1 Offline RAG benchmark: question → query → scored output

1. `rag/build_split.py:44-89` stratifies the reference corpus by DB with fixed random seed, asserts no ID overlap, and writes pool/test JSON.
2. `rag/build_retrieval_index.py:37-73` embeds pool questions and writes FAISS index plus row-aligned metadata.
3. `rag/build_prompts.py:443-596` loads test cases, retriever, metadata and schema cards. For each case it embeds the question, retrieves K rows, predicts DB, creates prompt and records neighbors/manifest.
4. `rag/generate_rag_mlx.py:187-313` loads the base model, applies chat template, generates, normalizes, records confidence metadata, checkpoints each case, writes manifest. The hosted alternative `rag/generate_rag_aoai.py:68-160` calls `AoaiClient` with similar checkpoint behavior.
5. `rag/score_rag.py:64-179` / `rag/score_rerank_arms.py:62-111` route candidates to the evaluator, and `evaluation/execute_queries.py:402-485` normalizes/guards/evaluates and records status/results.
6. Recorded outputs support comparison; a successful query execution is not by itself proof of semantic correctness. Correctness requires `results_match` against gold, and the result oracle has edge cases described below.

```mermaid
sequenceDiagram
  participant Op as Operator
  participant Split as split/index/prompt scripts
  participant Ret as FAISS/Azure Search
  participant Gen as MLX or Azure OpenAI
  participant Eval as evaluator + AST guard
  participant DB as MongoDB Atlas
  participant FS as result files
  Op->>Split: run preparation and prompt build
  Split->>Ret: embed and retrieve top K
  Ret-->>Split: row ids and scores
  Split->>FS: save prompts and manifest
  Op->>Gen: generate each prompt
  Gen->>FS: checkpoint prediction and manifest
  Op->>Eval: score prediction set
  Eval->>Eval: normalize + AST guard
  Eval->>DB: execute on selected DB
  DB-->>Eval: cursor/scalar/documents
  Eval->>Eval: materialize + compare with gold
  Eval->>FS: per-case result and aggregate score
```

**Interview trace:** corpus split → embed/retrieve similar exemplars → infer DB and construct schema/example prompt → generate PyMongo → normalize and AST-check → execute against that DB → compare result values to gold → persist per-case evidence and run manifest.

### 5.2 FastAPI `/query`

Trigger is HTTP POST with `question` and optional `execute` (`QueryRequest`, `service/app.py:37-40`). Pydantic requires a nonempty string; `create_app` captures configuration and requires `SERVICE_API_KEY`. Handler compares header key, enforces configurable max character count and fixed per-IP window, computes request ID and question SHA-256 prefix, then calls `RagPipeline.answer` (`service/app.py:85-134`).

Pipeline steps are timed/traced: embed → retrieve → select DB (`rank1` default, optional vote) → build shared prompt → Azure OpenAI → normalize → AST guard → ensure DB allowlist → optional execute against that one database → cap cursor rows → BSON-safe JSON conversion (`service/pipeline.py:112-156`). Execution exceptions are caught and returned as answer data. Embedding, retrieval, prompt or generation exceptions are not caught in `answer()` and can become HTTP 500s. `execute=false` returns generated query and safety state without DB result. `POST /query` response is a generated `request_id`, question hash, and `Answer` fields; it includes database, policy, retrieved IDs, query, safety/rejection reason, rows/count/truncated/error, model, token counts, and stage latency. Exact serializer behavior follows FastAPI/Pydantic/dataclass behavior and should be confirmed with an API contract test; repository tests cover response shape (`tests/test_service.py`).

```mermaid
sequenceDiagram
  participant C as Client
  participant A as FastAPI
  participant P as RagPipeline
  participant S as Azure Search/FAISS
  participant O as Azure OpenAI
  participant M as MongoDB Atlas
  C->>A: POST /query + x-api-key
  A->>A: validate body, key, length, per-process IP window
  A->>P: answer(question, execute)
  P->>P: embed(question)
  P->>S: retrieve top K
  S-->>P: neighbors
  P->>P: choose DB + build prompt
  P->>O: chat completion
  O-->>P: generated query + usage
  P->>P: normalize + AST guard + DB allowlist
  alt safe and execute=true
    P->>M: eval guarded expression on selected DB
    M-->>P: rows/cursor or exception
    P->>P: cap rows + JSON-safe conversion
  end
  P-->>A: Answer + stage timings
  A-->>C: JSON response
```

### 5.3 Streamlit live demo

Curated mode is the default and renders stored examples (`demo_ui/app.py:63-128`). Live mode accepts a free-form question, database name, arm, adapter variant, and optional Atlas execution toggle (`:130-208`). Baseline uses the benchmark’s large prompt, RAG performs local FAISS lookup and builds a prompt, fine-tuned loads the selected local adapter (`demo_ui/live_inference.py:213-311`). Models and FAISS metadata are cached within the process. Optional execution calls `normalize`, `safe_eval_query`, validates DB against `known_databases`, materializes result and converts BSON values (`:327-404`). Atlas operation is off by default. Exceptions are shown to the user. No Streamlit authentication or explicit access control is implemented in this app; deployment/network boundary is not specified.

```mermaid
sequenceDiagram
  participant U as Demo user
  participant UI as Streamlit app
  participant LI as live_inference
  participant R as FAISS / local schema files
  participant MLX as MLX-LM
  participant DB as Atlas (opt-in)
  U->>UI: select curated example or enter question/DB/arm
  alt curated
    UI->>UI: load stored predictions and gold
  else live
    UI->>LI: run_baseline / run_rag / run_finetuned
    LI->>R: load cached index, metadata, cards (RAG only)
    LI->>MLX: generate query with chosen prompt/adapter
    MLX-->>LI: query text
    opt Execute against Atlas selected
      LI->>LI: DB allowlist + normalize + AST guard
      LI->>DB: execute and materialize result
      DB-->>LI: JSON-safe result or error
    end
    LI-->>UI: query and optional execution result
  end
  UI-->>U: render query, result, gold comparison
```

### 5.4 Data preparation and fine-tune workflow

`fine_tuning/prepare_data_23db.py` partitions DB names into schema batches (with explicit collision groups), reads training examples from the few-shot pool, builds batch-specific prompts, performs train/validation split, writes JSONL and a manifest containing literal prompts. The test set is not used for preparation according to its code comments and checks. MLX-LM consumes the JSONL; `generate_predictions_23db.py` reads manifest prompts by database rather than recomputing. This avoids drift between train/inference schema batches. Source lines: `prepare_data_23db.py:83-125, 132-168, 179-321`; generator `:69-173`; training config `lora_config_23db_1000iter.yaml:80-105`.

## 6. Low-Level Design

### 6.1 Important classes and contracts

| Type/module | Responsibility and key contract | Dependencies / design notes |
|---|---|---|
| `Retriever` Protocol (`rag/retrievers.py:59-71`) | `search(question, qvec, k) → list[(row, score)]`, `describe() → provenance` | Strategy seam makes FAISS/Azure interchangeable. Scores differ semantically by backend and are labeled. |
| `FaissRetriever` (`:74-101`) | Loads index and returns top rows/scores | Lazy FAISS import after Torch to avoid noted libomp load conflict. |
| `AzureSearchRetriever` (`:135-209`) | Vector, hybrid, semantic search; maps Azure hit IDs to integer metadata rows | Credentials can be key or Entra. Hybrid uses BM25+vector with RRF; semantic uses Azure semantic ranker. Requires exact K hits. |
| `AoaiClient` (`rag/aoai_client.py:49-82`) | Holds OpenAI client or refreshes Entra token; `complete()` returns cleaned query, raw text, model, finish reason, token use | Thin adapter; timeout 60s and max retries 6 passed to SDK. No app-level retry loop/backoff or circuit breaker. |
| `Answer` dataclass (`service/pipeline.py:50-64`) | Typed response state for query, policy, IDs, safety, rows, errors, model/token/timing | Mostly serialization container; no invariant validation beyond call logic. |
| `_Timer` (`:82-95`) | Measures stage duration and optionally creates tracing spans | Stage timing in `finally`; exceptions still propagate unless caller catches them. |
| `RagPipeline` (`:97-156`) | Dependency-injected sequential online RAG and execution | Constructed once. Validates policy and requires nonempty schema allowlist. Only Atlas execution is broadly caught. |
| `QueryRequest` (`service/app.py:37-40`) | Request DTO with nonempty `question` and `execute=True` default | Max character bound enforced in endpoint, not model field. |
| `FixedWindowLimiter` (`:42-65`) | `allow(key) → bool`, N requests per 60s window, process-local lock | Correctness is local per worker/process; memory map has no expiry cleanup for old keys, no distributed coordination. |
| `_DialectFixer` / `normalize` (`normalize.py:37-123`) | AST/text normalization from model dialect habits to Python syntax | Parse failures return original text; normalization is not a semantic validator. |
| `check_query_is_safe` (`evaluation/execute_queries.py:197-230`) | Static policy over Python AST and literal query documents | Rejects unknown names/methods, forbidden attributes/operators, unsafe Mongo operators and stages. Does not establish database-level read-only permissions. |
| `results_match` (`:350-390`) | Multi-tier value comparison for result lists/scalars | Ignores row ordering; exact/key-tolerant tiers risk masking field identity differences; audit script examines false positives. |

### 6.2 Class diagram

```mermaid
classDiagram
  class Retriever {
    <<Protocol>>
    +search(question, qvec, k) list~row,score~
    +describe() dict
  }
  class FaissRetriever {
    +search(question, qvec, k)
    +describe()
  }
  class AzureSearchRetriever {
    +mode
    +search(question, qvec, k)
    +describe()
  }
  Retriever <|.. FaissRetriever
  Retriever <|.. AzureSearchRetriever
  class RagPipeline {
    +embed
    +retriever
    +metadata
    +cards_by_db
    +generate
    +mongo
    +answer(question, execute) Answer
  }
  class Answer {
    +database
    +query
    +safe
    +rows
    +error
    +latency_ms
  }
  class AoaiClient {
    +client()
    +auth_mode
  }
  class QueryRequest {
    +question: str
    +execute: bool
  }
  class FixedWindowLimiter {
    +allow(key) bool
  }
  class ASTGuard {
    +check_query_is_safe(query) tuple
  }
  RagPipeline --> Retriever : injected
  RagPipeline --> AoaiClient : through generate callable
  RagPipeline --> Answer : returns
  RagPipeline --> ASTGuard : invokes
  QueryRequest --> RagPipeline : endpoint passes fields
  FixedWindowLimiter --> QueryRequest : rate-gates endpoint
```

### 6.3 Actual patterns and weaknesses

- **Strategy/port-adapter seam:** `Retriever` Protocol with FAISS/Azure implementations. This is implemented, not merely proposed.
- **Dependency injection:** `RagPipeline.__init__` accepts functional and service dependencies; tests pass fakes (`service/pipeline.py:97-110`; `tests/test_service.py`).
- **Adapter:** `AoaiClient` adapts Azure OpenAI/Entra auth to a `complete()` callable; retrievers adapt SDK responses to row-score tuples.
- **Factory/wiring function:** `build_pipeline_from_env` performs composition and selects retriever (`service/pipeline.py:159-190`); this is a simple factory/composition root.
- **Checkpoint/resume:** batch generators load prior outputs and persist after each case (`rag/generate_rag_mlx.py:85-115, 225-285`; baseline and FT scripts have analogous functions).
- No general Repository abstraction, domain event bus, observer-based internal event system, or broad use of interfaces is present. `_Timer` provides optional tracing and latency capture; it is not a general event observer.
- Structural weakness: multiple script modules alter `sys.path`, configuration parsing is partly duplicated, some research logic assumes file layouts, and service/core code imports evaluation modules for execution policy. Maintainability is oriented around experiments and shared files rather than a stable public library API.

## 7. API and Integration Design

### 7.1 Internal HTTP endpoints

| Method / route | Request | Response | Auth / validation / errors / side effects |
|---|---|---|---|
| `GET /healthz` (`service/app.py:106-115`) | No body | `status`, `db_policy`, `top_k`, `retriever`, `n_databases` (some null before lifespan completes) | No API-key auth; returns config/readiness summary; no external call in handler. It may report `starting` while pipeline is absent. |
| `POST /query` (`:117-134`) | `{"question": string, "execute": bool=true}`; nonempty string from `QueryRequest` | request ID, question SHA-256 prefix, `Answer` dataclass fields | Requires `x-api-key`; constant-time compare; > configured max chars → 400; rejected key → 401; exhausted in-process rate limit → 429. Pipeline/retrieval/model errors can propagate as 500. If `execute=true`, downstream Atlas read is a side effect on resources but intended read-only. |

The handler does not explicitly declare `response_model`, and request field `execute` accepts a bool via Pydantic coercion rules. OpenAPI output and exact serialization/validation status behavior are not recorded here beyond service tests. No pagination API exists; row cap truncates results.

### 7.2 External integrations

| Service | Purpose / method | Auth and payload | Retry, timeout, limits, risks |
|---|---|---|---|
| MongoDB Atlas | Read/query execution and gold/result capture via PyMongo | Mongo URI from env/local config; Azure docs record intended secret reference and read-only identity. Query is Python expression evaluated with DB handle. | Shared `atlas_env.connect` configures 8s server selection and 60s default socket timeout; service passes 15s socket timeout (`service/pipeline.py:183`). `MONGO_SOCKET_TIMEOUT_MS` configurable. PyMongo internal retry behavior is SDK behavior; explicit app retry absent. Offline result comparison and service max-row cap differ. A read-only DB user is a necessary independent control. |
| Azure AI Search | Optional vector/hybrid/semantic retrieval | Vector payload from local MiniLM; lexical text for hybrid/semantic; query key or Entra identity (`rag/retrievers.py:159-193`). | Azure SDK call; explicit application timeout/retry/circuit breaker not visible. Hybrid candidates use vector K 50; exact K count enforced. External account/resources can disappear. |
| Azure OpenAI | Hosted generator | Chat messages split system/user; temp 0, seed 42, max 300; API key or Entra token (`rag/aoai_client.py:22-103`). | SDK max_retries=6, timeout=60s; no app-level fallback. No explicit rate limiter for provider quota besides API caller limiter. Outputs may vary even at temperature 0; response fingerprint and usage captured. |
| Hugging Face Hub | Downloads model/tokenizer and embedding artifacts | Model identifier and repo settings; local credential may be required for configured gated artifacts. | Library-level download behavior; not a query-time external dependency once cached/baked. Version/revision pinning should be verified per manifests. |
| Application Insights | Optional tracing in service | Connection string enables `configure_azure_monitor` and spans (`service/app.py:68-76`; `_Timer`). | If instrumentation setup fails at startup, pipeline lifespan can fail. No alert rules are in repo. Current ingestion/resource state unknown. |
| Azure Container Apps / ACR / Key Vault / NAT | Historical deployment | Azure CLI scripts and plan specify container image, environment, secrets and network boundary. | Operational scripts can create/update/delete infrastructure; not executed during this analysis. Checked-in plan says teardown completed. Current resource state unknown. |

### 7.3 Integration risks

- Provider or index outage blocks generation/retrieval; no serving fallback or circuit breaker.
- Azure SDK retry/timeout defaults are not configured explicitly for Search, so latency bounds are **Unknown — requires confirmation**.
- Model timeout is 60 seconds, but model call may incur multiple retries; endpoint does not set an overall request deadline.
- Azure OpenAI and retrieval success are not equivalent to query correctness; LLM outputs require downstream guard and result comparison.
- Configuration can switch backend by environment, so runtime must be checked against intended experiment settings. Manifests capture much of the offline provenance, but current service config is not auto-attested in every response.

## 8. Database and Data Model

### 8.1 Persistence inventory

- **Application result persistence:** files (JSON/JSONL/CSV/FAISS/manifests/adapter weights/plots), no application-owned database.
- **Operational query target:** MongoDB Atlas, with Mongo databases/collections corresponding to the Spider-derived task data.
- **Local data:** JSON collection dumps under `database/mongodb` support schema-card generation; only a subset of complete corpus appears as local dumps. SQLite exists for limited source/cross-check paths.
- No SQLAlchemy, ORM models, relational migrations, schema migration framework, or Mongo collection migration scripts were found. `sqlite_to_mongo.py` is an import/conversion script, not an ongoing migration system.

### 8.2 Logical entities (file-level, not relational tables)

| Entity | Observed fields | Meaning |
|---|---|---|
| Reference case | `id`, `question`, `database`, `normalized_query`, `gold_collections`, `complexity`, `source` | Hand-verified NL-to-query example corpus. |
| Prompt case | test ID/question/gold DB/predicted DB/database match/retrieved IDs/neighbors/system prompt | Frozen retrieval/prompt experiment input. |
| Generated prediction | case ID/question/database/predicted DB/generation/confidence/prompt manifest link | Model output and provenance. |
| Execution result | ID/database/query/question/result/status | Gold or generated query execution record. |
| Few-shot metadata row | ID/question/database/complexity/normalized query | Row-aligned mapping for vector index results. |
| Schema card | database, collection, field/type map, FK edges | Prompt schema material derived from local dump and annotations. |
| Manifest | generated timestamp, git state, script, hashes, model/adapter/runtime/arm/settings | Run provenance metadata; shape varies by script. |

Mongo domain schema is intentionally task-specific and dynamically described by local JSON dumps rather than application ORM models. Primary keys, index definitions and constraints for target database collections are not exhaustively modeled in source. Atlas indexes, transaction rules, sharding, backup/retention policies and connection-pool tuning are **Unknown — requires confirmation**.

### 8.3 ER / data relationship view

```mermaid
erDiagram
  REFERENCE_CASE ||--o{ FEWSHOT_METADATA : split_into
  REFERENCE_CASE ||--o| HELDOUT_CASE : split_into
  FEWSHOT_METADATA ||--|| VECTOR_ROW : row_aligned_with
  HELDOUT_CASE ||--o{ RETRIEVED_NEIGHBOR : retrieves
  RETRIEVED_NEIGHBOR }o--|| FEWSHOT_METADATA : references
  HELDOUT_CASE ||--o{ GENERATED_PREDICTION : receives
  GENERATED_PREDICTION ||--o| EXECUTION_RESULT : scored_as
  GENERATED_PREDICTION }o--|| SCHEMA_CARD : prompt_uses
```

This diagram describes file-level experiment records only. It is not an ER diagram of the Spider business databases; no complete cross-database ER model can be established.

### 8.4 Vector/RAG data

- Text embedded: question only; embedding model `sentence-transformers/all-MiniLM-L6-v2`, raw Transformers tokenizer/model, attention-mask mean pooling, L2 normalization, 384 dimensions (`rag/embed_utils.py:21-57`).
- Index: FAISS `IndexFlatIP`, exact search over normalized vectors; inner product corresponds to cosine similarity (`rag/build_retrieval_index.py:47-56`).
- Metadata: `fewshot_metadata.json` row aligned to FAISS index; IDs may have heterogeneous JSON types, so backend contract uses row indices for FAISS and Azure `id` strings converted to row integer (`rag/retrievers.py:10-14, 85-88, 190`).
- Azure index manifest and source establish a remote vector field; Azure vector index is an optional experiment/serving backend, not an app-owned persistent data store.
- Retrieval filter by tenant/user is absent. No conversation history, persisted prompts, feedback table, or production evaluation dataset service is implemented.
- Chunking is not used: corpus items are question/query exemplars rather than arbitrary long documents. Reranking is optional experimental code; it uses a cross-encoder after candidate retrieval (`rag/rerank.py:82-179`).

## 9. AI / ML / LLM Architecture

### 9.1 Model arms

| Arm | Model/path | Prompt/context | Generation settings and persistence |
|---|---|---|---|
| Baseline | `mlx-community/Qwen2.5-Coder-1.5B-Instruct-bf16`, MLX-LM (`generate_baseline_mlx.py:105, 283-383`) | Broad/full schema assembled from test-slice DB set; no retrieval examples. | Default max tokens 300; greedy generation in current MLX path; per-case checkpoint and manifest. |
| RAG local | Same base Qwen model, no adapter (`rag/generate_rag_mlx.py:82, 187-313`) | Top-K exemplars + predicted DB full schema + optional FK/type notes. | Greedy by default, max tokens 300; optional multiple samples/temp and modal selection; per-case outputs include logprob-derived fields. |
| Fine-tuned | Same base model with LoRA adapter (`fine_tuning/generate_predictions_23db.py:49, 131-159`) | DB-to-batch prompt loaded from split manifest, not predicted at runtime. | 23-DB 1000-iteration config exists; local MLX. Model behavior is conditional on caller-provided DB, unlike baseline retrieval DB prediction. |
| Hosted generator | Azure OpenAI deployment setting; recorded experiment names gpt-4o (`rag/aoai_client.py:22-103`) | Same shared RAG prompts. | Temperature 0, seed 42, max 300; SDK retries 6, 60s timeout. Current deployment/model availability is not checked. |

### 9.2 RAG pipeline, implemented vs absent

**Implemented:** fixed split; question embedding; exact FAISS and alternative Azure vector/hybrid/semantic retrievers; K-neighbor retrieval; optional offline cross-encoder reranking; rank-1 or majority-vote DB prediction; schema-card construction; hand-maintained FK annotations; prompt assembly; local/hosted generation; run manifests; separate retrieval ranking and answer execution evaluation.

**Not implemented in this RAG path:** document parsing or long-document chunking; online ingestion service; automatic schema discovery from live Atlas at each request; BM25 locally (lexical retrieval exists only through Azure hybrid); general-purpose hybrid score fusion across independent stores; a learned reranker trained on project feedback; conversation memory; source citation/answer grounding UI; feedback loop; tenant/user retrieval filters. Schema cards come from local JSON dumps and static annotations, so they can become stale.

```mermaid
flowchart LR
  Q[Natural-language question] --> E[MiniLM mean pooled embedding]
  E --> R{Retriever}
  R -->|FAISS exact IP| F[Top-K rows]
  R -->|Azure vector / hybrid| A[Top-K rows]
  F --> Optional[Optional cross-encoder rerank offline]
  A --> Optional
  Optional --> DB[Rank-1 or vote selects DB]
  F --> Examples[Neighbor questions + queries]
  A --> Examples
  DB --> Schema[Local schema cards + FK/type notes]
  Examples --> Prompt[System prompt]
  Schema --> Prompt
  Prompt --> LLM[Qwen MLX or Azure OpenAI]
  LLM --> Normalize[Normalize query text]
  Normalize --> Guard[AST and DB allowlist]
  Guard -->|safe and execute requested| Mongo[(Atlas read query)]
  Guard -->|unsafe / execute false| Result[Query and safety response]
  Mongo --> Cap[Row cap + BSON serialization]
  Cap --> Result
```

### 9.3 Agent architecture

No agent orchestration framework, planner, tool loop, graph/state machine, autonomous tool selection, or multi-step LLM agent was found. The service is a deterministic RAG pipeline that makes one configured generation call and optionally evaluates the generated expression. It has no human approval workflow. This should be described as **LLM-backed query generation/RAG**, not an agentic system.

### 9.4 Evaluation and quality

- The primary end-to-end measure is result execution accuracy, not string similarity. `evaluation/execute_queries.py:350-390` compares result values with multiple tolerance tiers; the audit in `evaluation/audit_false_positives.py` examines potential false positives.
- Retrieval has Recall@K, reciprocal rank, nDCG, binary/graded relevance metrics (`rag/metrics_retrieval.py:20-145`, `rag/relevance.py:34-130`).
- Supporting offline metrics include CodeBLEU, BERTScore and SQL/gold cross-checks; these are auxiliary and do not replace execution correctness.
- Tests cover query normalization, result matching, AST policy, retriever config, retrieval metrics, and service logic (`tests/`). No test suite was run during this review.
- `run_manifest.py:48-158` records git SHA/dirty state, environment/platform, script and result hash plus run-specific config. Manifests vary and do not prove external resource identity/current state.
- Current documented canonical results in `CANONICAL_ARTIFACTS.md`/README are repository-recorded experiment outcomes. Exact reproduction, statistical interpretation, correctness of all gold labels and live Atlas equivalence were not independently revalidated for this dossier.

### 9.5 AI-specific failure scenarios

| Failure | Existing protection | Gap / consequence |
|---|---|---|
| Hallucinated collection/field or wrong DB | Retrieval examples/schema prompt; DB prediction metric; guard checks project DB allowlist | AST guard cannot validate collection/field semantic correctness; query may be safe but wrong. |
| Invalid syntax/JSON | Output is plain query text, not JSON schema; normalize then Python AST parse | Invalid expressions rejected; there is no structured output decoding contract. |
| Empty generation | Service marks unsafe with reason `empty generation` (`pipeline.py:133-139`) | No retry/fallback. |
| Empty retrieval/index corruption | No explicit empty-hit handling before `dbs[0]` in service; Azure retriever demands exact K; FAISS may return invalid row indexes depending on index state | Can cause request exception or invalid metadata lookup. Needs observed runtime test. |
| Wrong tool selection | Not applicable as an agent; there is no model-directed tool picker | Deterministic Python path only. |
| External tool/query errors | Atlas execution caught and returned in `Answer.error` | Search/model failures can propagate; error strings may include backend details. |
| Model timeout/rate limit | Azure SDK configured retries and timeout | No fallback/circuit breaker or overall route deadline. |
| Context overflow | max tokens and configuration; compact retrieved K/schema | No explicit prompt-token preflight/truncation policy. SDK/model rejects or truncates behavior needs confirmation. |
| Prompt injection in question/examples | Prompt says output query; AST safety limits syntax and one DB | No explicit instruction hierarchy or adversarial prompt-injection detector. Retrieved examples are corpus-controlled but user question can manipulate model. |
| Misleading confidence | logprob/self-consistency fields can be recorded in MLX arm | No calibrated confidence model; hosted generation path does not establish calibrated confidence. |
| Non-deterministic model/DB oracle | seed/temp and manifests for provider; generation repeats recorded | Temperature 0 does not guarantee identical hosted output; Mongo tie ordering can vary; statistical claims must account for paired oracle noise. |

## 10. Security, Reliability and Performance

### 10.1 Security

**Implemented:** nonempty request validation; API-key comparison with constant-time helper; question max length; per-process fixed-window rate limiter; API logs use a SHA-256 prefix rather than raw question in service logger; DB allowlist from schema cards with empty-list startup failure; AST restrictions for calls/names, private attributes, cross-database backreferences, dangerous operators/stages, nonliteral Mongo document keys; no builtins in service `eval`; one selected DB handle exposed; row cap; default `execute=true` is explicit in request model but can be set false; shared Atlas connection timeouts (`service/app.py:37-65, 117-134`; `service/pipeline.py:103-153`; `evaluation/execute_queries.py:101-230`).

**Boundaries/risks:** `eval()` still executes Python in-process and the AST checker is a hand-built policy, not a hardened sandbox. Database read-only credentials and network controls are independent required controls, not enforceable by the query parser. The offline evaluator’s `safe_eval_query` uses Python `eval` after the checker; the service gives a reduced builtins mapping. Error messages returned from Atlas can reveal operational details. `client_ip()` trusts the first `X-Forwarded-For` element (`service/app.py:79-82`); safe only if trusted ingress sanitizes it. Rate limit map is process-local and old client keys are not pruned. No CSRF concerns apply to API by default, but no CORS policy/authenticated Streamlit boundary is established. No prompt injection control beyond query AST policy. No request body byte limit is visible beyond question character length.

Secrets are loaded from env/ignored files, not embedded in source in the inspected code paths; no values are included here. The checked-in Azure deployment record states secret references/managed identity, but present configuration is unknown. Avoid publishing or committing local credential files.

### 10.2 Reliability

- **Timeouts:** shared Atlas connector uses server-selection and socket timeouts; service reduces socket timeout to 15 seconds by default. Hosted model has 60s request timeout and SDK retries=6. Azure Search explicit limits are not configured in these modules.
- **Retries:** Azure OpenAI SDK retry setting; no explicit retries for FAISS, Search or full pipeline; no circuit breaker.
- **Idempotency:** generation calls have no request idempotency key. Read-only queries reduce duplicate-write risk, but duplicate request cost/latency remains. Offline generator checkpoints by case ID; a resumed output keyed by ID may reuse older results unless prompt/manifest identity is checked as designed by its loader.
- **Graceful degradation:** generation with `execute=false` returns query without DB execution. No automatic provider fallback. Service execution failure is represented in answer; other stage failures may return 500.
- **Health:** `/healthz` reports pipeline state/config and does not test live dependencies. A successful health response is not proof Search/OpenAI/Atlas are currently reachable.
- **Concurrency:** sync endpoints run in FastAPI threadpool; shared Mongo client is thread-safe. Model client/embedder/retriever and rate limiter process state are shared; no concurrency limits, backpressure or queue.

### 10.3 Performance and scaling

- Embedding uses one question at a time in online service and in prompt build; no request batching.
- FAISS FlatIP performs exact scan. At current corpus size this is a simple CPU approach; scaling to very large corpus may need approximate/distributed search, but no such requirement is established.
- Service pipeline preloads the embedder, metadata, cards, retriever, model client, and Atlas client at startup. Docker downloads model weights at build (from Dockerfile). Single Uvicorn worker limits process-local duplicate models but also limits CPU-level parallelism.
- Dominant hosted latency in recorded smoke results is model generation; report numbers are historical, not current SLA. The README/exports record smoke results and cold start; current service operation is unknown.
- No application cache for identical online questions, no response cache, no token budget preflight, no streaming output. Demo does cache MLX models and retrieval assets process-wide.
- Horizontal replicas would multiply local limiter counts and model/resource memory. Atlas connection pools and Azure quota become shared bottlenecks. No autoscaling configuration source is checked in beyond historical deployment scripts/docs.

## 11. Testing Strategy

Tests inventoried but **not run** (the user asked for analysis; no verification run was requested). There are five pytest modules:

| Test file | What it covers | What it does not prove |
|---|---|---|
| `tests/test_scoring.py` | Output normalization, result matching tiers, empty/result shapes, AST allow/deny cases, BSON conversion, cursor materialization | Live Atlas semantics, all possible AST escapes, model quality. |
| `tests/test_query_safety.py` | Safe real-query samples, writes/JS, dynamic operators, Python escape, cross-DB references, arithmetic blowups | Formal sandbox security; database account permissions. |
| `tests/test_retrievers.py` | CLI naming/options, unknown modes, settings precedence/errors, FAISS row-score ordering | Live Azure Search parity/auth, retriever latency. |
| `tests/test_metrics_retrieval.py` | Recall, RR, DCG/nDCG, relevance extraction, edge cases | Correctness of experiment annotations or service-level retrieval. |
| `tests/test_service.py` | Prompt parity, pipeline policies, empty allowlist, rejection, row cap, error-as-data, latency, auth, length/rate limits, privacy log assertion, AOAI request shape | Real cloud auth, dependency outages at scale, full HTTP integration against Atlas, TLS/network config. |

No CI workflow or coverage report was found in the tracked inventory. There are no explicit end-to-end tests that make real provider/model calls in the ordinary pytest suite according to test structure; external acceptance is represented by recorded result artifacts, not a test harness run during this task. Critical untested/externally dependent paths include live Entra auth, Search query failures/timeouts, current Atlas permissions, full generated query quality, concurrent load and real ingress/IP forwarding behavior.

## 12. Deployment and Operations

- `service/Dockerfile` is the build artifact; one Uvicorn worker, port 8000. A `service/requirements.txt` exists, along with root research dependencies.
- `infra/deploy.sh` performs Azure provisioning/update operations; `pause.sh` disables ingress/scales down and lists resources; `resume.sh` re-enables ingress with a current-IP rule. They source local `azure.env`. Do not run them without intentional operator context.
- `service/smoke.py` can query an endpoint, replay test cases, compare result rows to gold, and record latency; a cold-start mode polls replica count.
- `results/azure_smoke.json`, `azure_cold_start.json`, `azure_appinsights_latency.csv`, `azure_export/` and manifests record historical service measurements/exports. `docs/AZURE-PLAN.md` says deployment completed and later says resources were deleted. This is evidence of an earlier deployment followed by recorded teardown, not current availability.
- Logging: service writes request ID, question hash, selected DB, safety, row count, error presence and latency; no question text in service handler log. Other research/demo loggers may include question excerpts or raw queries; logging policy is not globally uniform.
- Metrics: in-process stage latency and optional App Insights tracing. Alerting and SLO definitions absent from source.
- Rollback: deployment scripts update via Azure CLI; no explicit automated rollback pipeline or release workflow found. Image/revision data exists in manifests/exports.
- Infrastructure as code: no Terraform/Bicep/Kubernetes manifests observed; provisioning is shell/CLI driven. Current resources, domains, TLS termination, ingress rules, identity roles and secret references are **Unknown — requires confirmation**.

## 13. Engineering Trade-offs

| # | Existing decision | Advantages | Costs / alternatives and interviewer challenge |
|---:|---|---|---|
| 1 | Execution-based answer scoring rather than query-string match | Checks semantics on task data; tolerates harmless syntax variation | Oracle depends on deterministic data/result semantics; challenge false positives and nondeterministic sort ties. |
| 2 | Flat exact FAISS IndexFlatIP | Simple, exact, reproducible, low overhead at 1,213 examples | O(N) search; use IVF/HNSW or managed vector service if corpus/query load grows. Why is corpus size the right threshold? |
| 3 | Question-only MiniLM embeddings | Focuses retrieval on user intent and keeps query syntax from dominating | May fail on schema/domain ambiguity and similar DBs; how to incorporate schema/metadata? |
| 4 | Top-K exemplars plus full selected-DB schema | Gives both examples and authoritative context | Context grows with K/schema and wrong DB selection contaminates prompt; how measure context utilization? |
| 5 | `rank1` vs majority-vote DB policies | Makes DB choice explicit and experimentable; rank1 uses similarity order | Rank1 sensitive to one nearest neighbor; majority vote loses similarity magnitude and has unusual tie-break; what confidence/abstention policy? |
| 6 | Local MiniLM embeddings and Azure Search alternatives | Same embedding space across backends; enables parity experiment | Hosted index lifecycle/config drift and network dependency; how version vectors/schema together? |
| 7 | Azure hybrid RRF experiment | Adds lexical matching to vector retrieval, can help exact terms | Extra managed dependency and ranking behavior; scores incomparable to cosine; when does lexical gain matter? |
| 8 | Cross-encoder reranking optional | More expensive semantic relevance refinement can improve ranking metrics | Additional latency/model dependency; repository results show ranking changes need not improve query correctness. What is the target metric? |
| 9 | MLX local Qwen for baseline/RAG/fine-tune | Same serving stack improves controlled comparison; local model costs/repro is attractive | Hardware/platform-specific, local memory constraints, model quality/latency; how portable is benchmark? |
| 10 | Hosted Azure OpenAI generator arm | Measures effect of a larger hosted model and can serve the service | Cost, quota, external nondeterminism, sensitive question transmission; what privacy/provider guarantees apply? |
| 11 | LoRA training with DB schema batches and collision groups | Fits context/memory; avoids known cross-database vocabulary collision | Prompt availability assumes target DB is supplied; operational DB identification problem is not solved by FT. Is this comparison task-equivalent to RAG/baseline? |
| 12 | Store per-case checkpoints and manifests | Resume long runs and preserve provenance | Partial/stale outputs can be reused; manifests can record dirty state but do not automatically invalidate results. How ensure artifact lineage is complete? |
| 13 | AST allowlist before `eval` | Rejects writes, dangerous operators, back-references, and unsupported syntax | Custom checker can miss unsafe semantics; should combine with read-only identity, isolation and server limits. Why eval at all? |
| 14 | Single selected DB and allowlist | Limits accidental cross-database access | Application allowlist cannot constrain Atlas credentials or server-side operators fully; how enforce least privilege at database level? |
| 15 | In-process fixed-window limiter | Minimal no-dependency protection; lock safe within one process | Burst boundary, per-IP spoofing/trust and per-worker multiplication; when move to gateway/Redis token bucket? |
| 16 | Cap service result rows instead of streaming | Bounds response size and materialization | Silent truncation affects correctness comparison; response exposes `truncated`, but caller must honor it. Should use pagination or output cap? |
| 17 | Synchronous endpoint handled by threadpool | Simpler code; slow calls do not block event loop | Threads can saturate and no explicit concurrency cap; would async SDK/queue help? |
| 18 | File-based experiment persistence | Easy to inspect, diff, reproduce locally | Large artifacts and schema/version drift, no concurrent transactional updates; when adopt database/object storage/experiment registry? |
| 19 | Local JSON dumps for schema cards | Repeatable prompts without live schema introspection | Drift risk and incomplete dumps/FK annotations; how detect/update schema safely? |
| 20 | Single worker and startup-loaded dependencies | Avoids duplicate model memory and warms pipeline | Lower concurrency, startup/cold-start cost; what happens at 10x traffic or replica scale? |

## 14. Scalability and Improvement Scenarios (Recommendations, not current behavior)

| Scenario | Current starting point | Possible next steps and trade-offs |
|---|---|---|
| Traffic increases 10× | Single worker per container, synchronous blocking calls, fixed-window in process | Load test; cap concurrent generation; add gateway-level quotas/backpressure; increase replicas carefully and move limiter state to shared gateway/storage. Verify model/provider quota and Atlas pools first. |
| External service unavailable | Search/OpenAI exception can fail request; no circuit breaker/fallback | Define safe fallback: cached answer only if idempotent/static, or return explicit 503; add timeouts/circuit breaker and alerting. Do not silently swap models/retrievers if experiment provenance matters. |
| Concurrent requests | FastAPI threadpool and shared clients; process-local limiter | Add concurrency/load tests, cap threadpool/in-flight LLM calls, verify shared model/client thread safety, make limiter distributed if multiple replicas. |
| Duplicate events/requests | No HTTP idempotency key or online response cache; generation can repeat and incur cost | Add caller request key and bounded idempotent cache only if question/config/model version uniquely scopes result; preserve audit trail. |
| Database slow | Atlas socket timeout (service defaults to 15s); caught as response error | Add server-side `maxTimeMS` where safely attachable, query shape/result budgets, indexes on target DB where authorized, per-stage timeout budget and slow query telemetry. |
| Model provider changes | Client wrapper abstraction is narrow but Azure OpenAI SDK specifics and prompt are shared | Introduce explicit provider adapter contract, golden prompt/output compatibility tests, canary evaluation and version pinning. Avoid claim of drop-in equivalence. |
| Multi-tenancy | No tenant/user identity or per-tenant DB/index/prompt filter | Define tenant identity and DB authorization, isolate secrets/data/index scope, audit, quotas, cache keys, data retention. This is architectural work, not a config toggle. |
| Data volume grows substantially | Exact FlatIP, file metadata, static local schema cards | Benchmark first; consider approximate/managed indexes, storage/versioning, incremental indexing, row-aligned metadata integrity checks. Preserve retrieval parity measurement. |
| Latency must fall | Recorded hosted generation dominates historical smoke latency; no streaming/batching | Provider/model selection, prompt/token reduction, warm replicas, stream partial query only if safe to withhold execution until full validation, CPU/ONNX embedder, explicit request budgets. Measure quality/cost trade-offs. |
| Stricter security | API key and custom AST guard; historical plan says network/identity protections | Use strongly isolated query execution, DB least-privilege scoped to intended DBs, trusted ingress headers, secret rotation, body limits, audit controls, prompt injection review, security testing. Current external controls require confirmation. |

## 15. Interview Question Bank

Questions are grounded in the checked-in implementation. “Unknown” identifies evidence the repository cannot provide; none of the prompts implies personal ownership.

### 15.1 Basic (15)

| # | Question | Why / concepts | References, repository evidence, unknown |
|---:|---|---|---|
| 1 | What problem does this project evaluate? | Scope and success metric | `README.md`; `evaluation/execute_queries.py:350-390`; evidence: NL→PyMongo arms and execution scoring; unknown: product/user requirements. |
| 2 | What are the three principal model arms? | Experimental design | `generate_baseline_mlx.py`, `rag/generate_rag_mlx.py`, `fine_tuning/generate_predictions_23db.py`; evidence: baseline/RAG/LoRA paths; unknown: your contribution. |
| 3 | Why is query string equality insufficient? | Semantic evaluation | `evaluation/execute_queries.py:350-390`; evidence: result-level comparison; unknown: correctness for all data edge cases. |
| 4 | How is the held-out set created? | Leakage and reproducibility | `rag/build_split.py:40-89`; evidence: stratified split, seed 42, disjoint IDs; unknown: independent audit of all prior splits. |
| 5 | What does the retriever return? | Interface contract | `rag/retrievers.py:59-101`; evidence: metadata row and score; unknown: external Azure state. |
| 6 | What embedding model and pooling are used? | Embedding representation | `rag/embed_utils.py:21-57`; evidence: MiniLM, masked mean pool, L2 norm; unknown: exact downloaded revision in every historical run. |
| 7 | What goes into the RAG prompt? | Context construction | `rag/build_prompts.py:398-440`; evidence: retrieved examples, DB schema, FK/numeric notes; unknown: token counts for all cases. |
| 8 | What is the baseline prompt condition? | Fair comparison | `generate_baseline_mlx.py:159-243`; evidence: broad full-schema prompt; unknown: exact parity for every historical run. |
| 9 | What normalizer transformations matter? | Output handling | `normalize.py:37-123`; evidence: shell-like null/bool/method rewrites and fallback; unknown: full grammar coverage. |
| 10 | Which HTTP routes exist? | API contract | `service/app.py:106-134`; evidence: GET health and POST query; unknown: live service address/state. |
| 11 | What fields does a query request contain? | DTO validation | `service/app.py:37-40`; evidence: question and execute flag; unknown: published API versioning policy. |
| 12 | How does the endpoint authenticate? | API security | `service/app.py:87-89, 117-122`; evidence: API key with constant-time compare; unknown: current key rotation/deployment. |
| 13 | What database is queried? | Data dependencies | `atlas_env.py:80-109`; evidence: MongoClient/Atlas URI config; unknown: live cluster availability. |
| 14 | Does the code contain an LLM agent? | Accurate AI terminology | Service pipeline and generator call; evidence: one deterministic retrieval→generation path, no planner/tool loop; unknown: no untracked workflow. |
| 15 | How is a run made traceable? | Reproducibility | `run_manifest.py:91-158`; evidence: git/runtime/config/result hash metadata; unknown: completeness of old manifests. |

### 15.2 Intermediate (20)

| # | Question | Why / concepts | References, repository evidence, unknown |
|---:|---|---|---|
| 16 | Why use exact FAISS FlatIP here? | Complexity, scale fit | `rag/build_retrieval_index.py:47-56`; evidence: normalized vectors + exact index; unknown: production corpus growth. |
| 17 | How does FAISS row identity map to exemplar ID? | Data integrity | `build_retrieval_index.py:58-73`, `retrievers.py:10-14`; evidence: row-aligned metadata; unknown: integrity of every historical index rebuild. |
| 18 | What differs between vector and hybrid Search? | Retrieval semantics | `retrievers.py:135-193`; evidence: vector vs BM25+RRF vs semantic; unknown: current index configuration. |
| 19 | Why could better Recall/nDCG fail to improve execution accuracy? | Proxy metrics | `rag/eval_retrieval.py`, `rag/score_rag.py`; evidence: separate retrieval and execution metrics; unknown: whether recorded statistical conclusions generalize. |
| 20 | What does rank-1 change compared with majority vote? | Decision policy | `build_prompts.py:379-395, 512-520`; evidence: DB choice changes while all K examples remain; unknown: optimality outside test corpus. |
| 21 | How are schema cards created and where can they go stale? | Metadata lifecycle | `rag/schema_cards.py:34-51, 142+`; evidence: local JSON dumps + static FK annotations; unknown: dump freshness vs Atlas. |
| 22 | What does the AST guard reject? | Defense in depth | `execute_queries.py:101-230`; evidence: dangerous operators, names, methods, attributes, stages; unknown: formal completeness. |
| 23 | Why is `find_one()` special in result materialization? | Python/PyMongo data shapes | `execute_queries.py:253-293`; evidence: dict/None are handled separately; unknown: all custom return types. |
| 24 | How does result matching treat row and key order? | Oracle design | `execute_queries.py:315-390`; evidence: canonicalization and tolerant tier; unknown: acceptable false-positive rate in all cases. |
| 25 | How is the Azure OpenAI client authenticated? | Cloud identity | `rag/aoai_client.py:29-82`; evidence: API key or Entra token; unknown: current identity assignments. |
| 26 | What is the model timeout/retry policy? | Reliability | `aoai_client.py:49-64`; evidence: timeout 60s, SDK retries 6; unknown: effective total deadline under retries. |
| 27 | How does API execution bound response size? | Resource control | `service/pipeline.py:67-79, 141-153`; evidence: pull at most max_rows+1 and expose truncation; unknown: maximum BSON bytes. |
| 28 | How does service differ from offline scoring? | Environment parity | `service/pipeline.py`, `execute_queries.py`; evidence: service reduced builtins and row cap; unknown: whether all DB results match between targets. |
| 29 | What is measured by `/healthz`? | Health semantics | `service/app.py:106-115`; evidence: configuration/readiness, no external ping; unknown: dependency health policy. |
| 30 | Is rate limiting global across replicas? | Distributed state | `service/app.py:42-65`; evidence: in-memory dict + lock; unknown: production replica topology now. |
| 31 | How are long training prompts bounded? | Context/memory trade-off | `prepare_data_23db.py:83-100,132-168`; evidence: schema batches of up to four DBs; unknown: actual model truncation for all training rows. |
| 32 | Why does fine-tune generation read prompts from a manifest? | Train/serve consistency | `prepare_data_23db.py:46-54`; `generate_predictions_23db.py:69-88`; evidence: literal prompt reuse; unknown: manifest validation against adapter checksum. |
| 33 | How do checkpoints support recovery? | Batch reliability | `rag/generate_rag_mlx.py:85-115,275-285`; evidence: save each generated case; unknown: interrupted/corrupt file recovery. |
| 34 | What tests exist for the service? | Test strategy | `tests/test_service.py`; evidence: auth, limiter, prompt parity, row cap, failure data, logging; unknown: real external integration behavior. |
| 35 | Why is the Streamlit curated path different from live inference? | Demo reliability | `demo_ui/app.py:12-23,63-128`; evidence: stored examples vs local model call; unknown: audience/network exposure. |

### 15.3 Advanced (15)

| # | Question | Why / concepts | References, repository evidence, unknown |
|---:|---|---|---|
| 36 | Can this AST policy be considered a sandbox? | Threat modeling | `execute_queries.py:197-237`, `service/pipeline.py:133-153`; evidence: syntactic restrictions around eval; unknown: comprehensive exploit analysis. |
| 37 | What does the database allowlist fail to guarantee? | Authorization boundaries | `service/pipeline.py:103-107,137-145`; evidence: app checks predicted DB; unknown: actual Atlas role and per-DB grants. |
| 38 | What happens if a retrieved result list is empty or malformed? | Fault injection | `service/pipeline.py:119-125`; evidence: assumes neighbor metadata and DB list; unknown: resilience behavior across empty FAISS/Azure responses. |
| 39 | How would you make model/provider swap safe? | Abstraction and evaluation | `aoai_client.py`, `build_system_prompt`; evidence: narrow generator callable but provider-specific fields; unknown: output compatibility and cost target. |
| 40 | How does concurrency affect this service? | Thread safety/backpressure | `app.py:117-120`, `pipeline.py`; evidence: sync endpoints in threadpool and shared components; unknown: measured saturation and SDK/model thread safety. |
| 41 | How do duplicate HTTP requests behave? | Idempotency/cost | `app.py:128-134`; evidence: random request ID, no idempotency key/cache; unknown: caller retry patterns. |
| 42 | What is the overall request deadline when AOAI retries? | Timeout budgeting | `aoai_client.py:52-64`; evidence: per-client timeout/retries; unknown: end-to-end cancellation behavior in Uvicorn. |
| 43 | Does `X-Forwarded-For` provide a trustworthy client IP? | Proxy trust | `service/app.py:79-82`; evidence: first header element is trusted; unknown: ingress sanitization/config. |
| 44 | How could prompt injection lead to harm despite AST filtering? | LLM threat model | `build_prompts.py`, `execute_queries.py`; evidence: user controls question; guard blocks many unsafe operations; unknown: semantic exfiltration or resource abuse coverage. |
| 45 | How could a safe query still cause resource exhaustion? | Query budgets | `SAFE_PIPELINE_STAGES`, `atlas_env.py`, `service/pipeline.py`; evidence: stage/socket timeouts and row cap; unknown: server-side maxTimeMS, memory, expensive allowed aggregation. |
| 46 | What is the statistical unit of an arm comparison? | Paired evaluation | `rag/eval_retrieval.py:173-220`, result files; evidence: per-case paired analysis exists; unknown: independent reproducibility/oracle stability. |
| 47 | How might the result oracle over-credit a wrong answer? | Metric validity | `results_match`, `audit_false_positives.py`; evidence: key-tolerant value matching can ignore aliases; unknown: adjudicated false-positive prevalence. |
| 48 | How would multi-tenancy change this architecture? | Isolation design | No tenant model in service/app; evidence: global schema/cards/index/config; unknown: business requirements and data ownership. |
| 49 | What is the deployment rollback and secret-rotation story? | Operations maturity | `infra/*.sh`, Dockerfile, historical manifests; evidence: CLI deploy/pause/resume, no CI/CD workflow found; unknown: operational runbooks/current key rotation. |
| 50 | What claims about deployment or personal ownership are defensible? | Evidence discipline | `docs/AZURE-PLAN.md`, manifests, source; evidence: repository records earlier deployment and teardown; unknown: personal contribution, current cloud state, approval/role history. |

## 16. Unknowns and Clarification Required

- **Unknown — requires confirmation:** current Azure subscription resources, service URL, model deployment, identity permissions, Search index, Key Vault values, networking and whether teardown remained complete.
- **Unknown — requires confirmation:** current MongoDB Atlas cluster/access list, active credentials, database role scope, indexes, dataset freshness and availability.
- **Unknown — requires confirmation:** exact contributor ownership and what any individual personally implemented; this dossier deliberately makes no attribution.
- **Unknown — requires confirmation:** external business requirements, users, data sensitivity/retention constraints, availability target, traffic, cost ceiling and operational support expectations.
- **Unknown — requires confirmation:** provenance/license/redistribution terms for Spider-derived source data and model assets.
- **Unknown — requires confirmation:** whether current committed result files are all regenerated from the current source and which are canonical beyond the repository's canonical artifact index.
- **Unknown — requires confirmation:** confidence calibration and test-set representativeness for any deployment workload.
- **Unknown — requires confirmation:** full SQL/Mongo schema, indexes, constraints, transaction semantics, backup/recovery, and consistency guarantees of external DBs.
- **Unknown — requires confirmation:** exact API OpenAPI contract across FastAPI/Pydantic versions and real reverse-proxy header handling.
- **Not inspected as implementation evidence:** Word report, PowerPoint deck, notebook cell bodies beyond a static code-cell inventory, generated screenshots/figures pixel-by-pixel, compiled files and temporary `_to_delete` content. These may contain narrative/results but do not replace source verification.

## 17. Source Code Evidence Index

| Topic | Primary evidence |
|---|---|
| Baseline and schema prompt | `generate_baseline_mlx.py:105-383` |
| Dataset split and leakage checks | `rag/build_split.py:40-89` |
| Embedding and vector index | `rag/embed_utils.py:21-57`; `rag/build_retrieval_index.py:37-73` |
| Retriever interface/backends | `rag/retrievers.py:59-226` |
| Schema cards and FK annotations | `rag/schema_cards.py:8-228` |
| Prompt builder and DB selection | `rag/build_prompts.py:121-204,207-440,443-596` |
| RAG local / hosted generation | `rag/generate_rag_mlx.py:82-320`; `rag/generate_rag_aoai.py:68-160`; `rag/aoai_client.py:22-103` |
| Reranking / metrics | `rag/rerank.py:82-226`; `rag/metrics_retrieval.py:20-145`; `rag/relevance.py:34-130` |
| LoRA prep/config/generation | `fine_tuning/prepare_data_23db.py:83-321`; `fine_tuning/lora_config_23db_1000iter.yaml:80-105`; `fine_tuning/generate_predictions_23db.py:49-173` |
| Query normalization/safety/scoring | `normalize.py:37-123`; `evaluation/execute_queries.py:50-230,253-390,402-485` |
| Mongo connection | `atlas_env.py:37-109` |
| Service endpoint/wiring | `service/app.py:37-150`; `service/pipeline.py:50-190` |
| Streamlit/live execution | `demo_ui/app.py:63-319`; `demo_ui/live_inference.py:56-404` |
| Deployment and operations | `service/Dockerfile:1-31`; `infra/deploy.sh`; `infra/pause.sh`; `infra/resume.sh`; `service/smoke.py:47-173` |
| Tests | `tests/test_scoring.py`; `test_query_safety.py`; `test_retrievers.py`; `test_metrics_retrieval.py`; `test_service.py` |
| Provenance and recorded results | `run_manifest.py:48-158`; `CANONICAL_ARTIFACTS.md`; `results/` and `rag/data/*.manifest.json` |

## 18. Review Completion Summary

Inventoried tracked repository paths and Python module declarations; deeply traced the RAG retrieval/prompt/generation path, fine-tuning data contract, query normalization/safety/scoring, FastAPI wiring, Streamlit live execution, and deployment artifacts. Inspected test names and scope without running tests. Existing user edits in `docs/GUIDE.html`, `docs/STUDY-GUIDE.md`, and `docs/interview-prep.html` were left untouched. This is a source-based analysis, not a live deployment acceptance, security audit, model-quality reproduction, or personal-contribution assessment. See `PROJECT_FACTS_AND_UNKNOWNS.md` for concise claim boundaries.
