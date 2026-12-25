# Component-Level Implementation Trace

> **Paths on this page are from before the December 2026 move.** `src/nl2mongo/moved_files.csv` lists the new places of data and result files. To see the code as it was described, open commit `385762d`.

**Review date:** 2026-12-09  
**Purpose:** implementation-level companion to [the Engineering Dossier](ENGINEERING_DOSSIER.md). This document traces the important code paths, contracts, state and failures without repeating the full HLD. Source files were inspected; tests and external services were not executed. No code was changed.

## Inspection Ledger

### Completely inspected at source level

“Completely inspected” here means the principal implementation path and key helpers were read, with callers/contracts/errors followed in source. It does not mean runtime behavior was executed or every possible input was tested.

| Component | Source trace status | Relevant tests |
|---|---|---|
| HTTP API construction, auth, limiter, health/query routes | Complete source trace | `tests/test_service.py` |
| FastAPI RAG pipeline and output shaping | Complete source trace | `tests/test_service.py` |
| Embedding and retriever adapters (FAISS/Azure) | Complete source trace | `tests/test_retrievers.py` (FAISS/config focus) |
| RAG split, prompt construction, DB selection, provenance | Complete source trace | `tests/test_retrievers.py`; service prompt-parity tests |
| Schema-card discovery, snapshot fallback and type inference | Complete source trace | Covered indirectly by service tests; no dedicated current schema-card test file in `tests/` |
| Shared Azure OpenAI call and Azure batch generator | Complete source trace | `tests/test_service.py::test_complete_sends_exactly_the_g1_request` |
| Local baseline and RAG MLX generation paths | Complete principal path; shared generation helper inspected by interface, not every decoder-token edge | No dedicated generation integration tests in `tests/` |
| Query normalization, AST guard, execution/materialization, result comparison | Complete source trace | `tests/test_scoring.py`, `tests/test_query_safety.py` |
| 23-database fine-tuning data/prompt manifest and prediction path | Complete source trace | No dedicated fine-tuning pipeline test in `tests/` |
| Streamlit live inference and Atlas execution | Complete principal path | No dedicated demo UI test in `tests/` |

### Remains unverified

- **All external runtime behavior:** current Azure Search/OpenAI resources, Entra permissions, Atlas URI/role/network access, live model output and latency, and the current service deployment. Historical exports and plan/teardown notes do not prove current state.
- **Security completeness:** the AST policy has unit cases but was not subjected to a fresh adversarial review or runtime sandbox analysis. No policy is claimed to be a complete Python sandbox.
- **Performance under load:** concurrency, threadpool saturation, provider quotas, Atlas pool sizing, and replica behavior were not load-tested.
- **Notebook bodies and legacy research code:** notebook code-cell headers were inventoried earlier, but full notebook cells were not traced here. In particular, older Colab/Hugging Face paths may differ from current MLX scripts.
- **Secondary analysis components:** detailed internals of reranking, statistical analysis scripts, SQL-vs-gold reconciliation and false-positive audit are not re-traced here; see their source references in the dossier.
- **Model/tokenizer download revisions and exact dependency resolution:** source has identifiers and dependency declarations; every historical model artifact and runtime package set was not independently pinned/replayed.
- **Actual personal contribution, intended product behavior, data licensing and operational ownership:** **Unknown — requires confirmation**.

## 1. FastAPI Request Boundary and Pipeline (Highest operational significance)

### Files and entry points

- `service/app.py`: module export `app` is lazy via `__getattr__` (`:139-150`); `create_app(pipeline=None, env=None)` is the testable application factory (`:85-136`). Uvicorn entry is `service.app:app`.
- `service/pipeline.py`: `RagPipeline.answer()` is the per-request orchestration method (`:112-156`); `build_pipeline_from_env()` is the production composition root (`:159-190`).
- `service/smoke.py`: operator-side smoke/cold-start client (`:47-173`), not part of request serving.
- Dependencies: FastAPI/Pydantic, shared prompt builder, embedding model, retriever, schema cards, Azure OpenAI wrapper, Mongo connector, shared normalizer/guard and optional OpenTelemetry/App Insights.

### Configuration path

1. `_app_from_environment()` configures logging and calls `create_app()` with ambient `os.environ` (`app.py:139-141`). `__getattr__('app')` delays this until Uvicorn imports the app (`:144-149`).
2. `create_app` copies either process environment or the explicit `env` mapping, requires `SERVICE_API_KEY`, parses `MAX_QUESTION_CHARS` default 500 and `RATE_LIMIT_PER_MIN` default 10 (`:85-91`). Invalid integer strings fail during app construction. No positivity check is applied to these parsed values.
3. `TOP_K` default 10, `DB_POLICY` default `rank1`, `MAX_ROWS` default 50, and `MONGO_SOCKET_TIMEOUT_MS` default 15000 are read by `build_pipeline_from_env` (`pipeline.py:173-189`). The policy is checked by `RagPipeline.__init__` against `('rank1','vote')` (`:97-107`). There is no explicit positive-value validation for `TOP_K` or `MAX_ROWS`.
4. **Config injection boundary:** `create_app(env=...)` passes its mapping to `build_pipeline_from_env` for these service options, but `load_azure_settings()` and `load_aoai_settings()` read process `os.environ` and local config files themselves, while `atlas_env.connect()` also reads process environment/file. `_tracer()` reads process environment. Therefore an explicit test/config mapping does not inject the full set of external settings; isolated tests generally inject a pipeline and fake those integrations.

### Request trace

```mermaid
sequenceDiagram
  participant Caller
  participant FastAPI as service.app.query
  participant Limiter as FixedWindowLimiter
  participant Pipe as RagPipeline.answer
  participant Embed as embed_utils.embed
  participant Ret as Retriever.search
  participant LLM as aoai_client.complete
  participant Guard as normalize + AST guard
  participant Atlas as MongoClient / DB
  Caller->>FastAPI: POST /query, JSON, x-api-key
  FastAPI->>FastAPI: Pydantic QueryRequest validation
  FastAPI->>FastAPI: hmac.compare_digest, char limit
  FastAPI->>Limiter: allow(client_ip(request))
  FastAPI->>Pipe: answer(question, execute)
  Pipe->>Embed: embed([question])
  Embed-->>Pipe: float32 vector
  Pipe->>Ret: search(question, qvec, top_k)
  Ret-->>Pipe: ordered (metadata row, score) hits
  Pipe->>Pipe: select database, assemble shared prompt
  Pipe->>LLM: system prompt + user question
  LLM-->>Pipe: cleaned query + model/tokens
  Pipe->>Guard: normalize, AST policy, DB allowlist
  alt safe and execute=true
    Pipe->>Atlas: eval against one selected database
    Atlas-->>Pipe: scalar/document/cursor or exception
    Pipe->>Pipe: take_rows, BSON-safe conversion
  end
  Pipe-->>FastAPI: Answer dataclass
  FastAPI-->>Caller: request ID, question hash, Answer fields
```

### Boundary contracts and state

- `QueryRequest` is a Pydantic model: `question: str` has `min_length=1`; `execute: bool=True` (`app.py:37-40`). The endpoint then rejects `len(question)>max_chars` with HTTP 400. Whitespace-only questions pass the min-length validation. There is no explicit JSON body-size limit in this module.
- Missing/wrong `x-api-key` → 401; overlong question → 400; rate exhausted → 429 (`app.py:117-126`). The health route has no authentication and performs no dependency probe (`:106-115`).
- `client_ip` trusts the first `X-Forwarded-For` value if present; otherwise uses the socket peer (`:79-82`). Security of the rate key depends on ingress header sanitization.
- Request ID is a fresh 12-hex-character UUID prefix. The question hash is the first 16 hex characters of SHA-256. The service logger does not log question text; hash and model outputs are still identifying/operational data (`:128-134`).
- The endpoint is a synchronous `def`; FastAPI’s threadpool handles it. Internal embedding, Search, OpenAI and PyMongo operations are synchronous. Only application lifespan is `async`; there is no background task or streaming response.
- `FixedWindowLimiter.allow()` protects its dict update with a thread lock. State is per process, resets on restart, has no distributed sharing, and expired client keys are not removed. Fixed windows allow boundary bursts. Zero/negative configured limits have surprising behavior because values are not validated.
- `_Timer.stage` always records elapsed time in `finally`, optionally surrounds work with a tracer span (`pipeline.py:82-95`). Tracer creation uses ambient env; instrumentation import/config errors can fail pipeline startup.

### Pipeline order, branches and failure propagation

1. Constructor validates DB policy; sets allowlist to `frozenset(cards_by_db)`; refuses an empty allowlist; stores injected callables and clients (`pipeline.py:97-110`). It does not verify that every expected DB or every collection is represented.
2. `answer()` embeds a one-item list then retrieves `top_k` hits (`:112-120`). It indexes `metadata[r]` directly for each returned row; there is no local catch or range check. An empty hit list causes `dbs[0]` under `rank1` or a `max()` failure in majority vote. A `-1` FAISS row can index the last metadata row instead of being rejected if a short index returns FAISS sentinel indices.
3. It chooses `dbs[0]` for rank1 or `majority_vote_database(dbs)` for vote (`:121-125`). The prompt always includes the returned neighbors and selected DB schema with FK annotations enabled (`:127`).
4. The generator must return a mapping containing `generated_query`; missing key raises. `model`, `prompt_tokens`, and `completion_tokens` are optional and become `None` if omitted (`:128-132`).
5. The guard suppresses stdout from `normalize()` (which itself may print warnings/transform messages), sets empty text to rejection `empty generation`, then runs `check_query_is_safe`. It checks predicted DB against the schema-card allowlist only after generation (`:133-139`). This late check still prevents execution but may spend an LLM call for corrupt/out-of-scope retrieved metadata.
6. If `safe` and `execute=True`, it exposes one database object plus a small builtin mapping to Python `eval`, calls `take_rows`, then JSON-converts BSON date/ObjectId types (`:141-151`). Cursor output is read only through `max_rows+1` items to detect truncation. `None` becomes `[]`, dict becomes a one-element list, scalar stays scalar (`:67-79`).
7. Exceptions in Atlas `eval`, cursor iteration, conversion, etc. are caught and truncated to 300 characters in `Answer.error`; API still returns a normal `Answer` payload with HTTP 200 if the handler completes (`:152-156`). Embed/retrieve/generation/normalization/guard exceptions outside this execution `try` propagate and can become HTTP 500. Stage timing covers errors but the function does not return its partial `Answer` on a propagated exception.

### Actual behavior versus intended behavior

- Source comments describe a read-only production Atlas identity. That is an external permission boundary and is **not enforced or verified by this code**. Application AST guard + DB-name allowlist complement least-privilege credentials; they do not replace them.
- `MAX_ROWS` bounds row count, not total serialized bytes or individual document size. For scalar aggregates, `row_count` is `None`. The caller must inspect `truncated` before treating rows as a complete answer.
- `/healthz` reports `ok` when the pipeline object exists; no Search/OpenAI/Atlas ping occurs on the route. It is a process/pipeline readiness signal, not dependency health.
- Tests use fake components. They prove the injected path’s local behavior, not real SDK auth, remote schema, query execution, TLS or ingress behavior.

### Relevant tests and interview prompts

`tests/test_service.py:110-253` covers prompt parity, vote policy, empty allowlist, generated unsafe query blocked before DB access, cursor cap, route auth/length/rate, log text exclusion, latency field presence and AOAI request shape. It does not exercise live Azure/Atlas or multi-process limiter behavior.

Interview prompts: What exactly does `/healthz` establish? Which exceptions become HTTP errors versus `Answer.error`? Does max-rows bound memory for a single giant document? How would `X-Forwarded-For` be trusted safely? What changes when the limiter is scaled to multiple workers? What part of the read-only guarantee is code and what part is a DB permission?

## 2. RAG Retrieval and Prompt Construction

### Files, entry points and dependencies

- `rag/build_split.py::main()` creates few-shot/test partitions.
- `rag/embed_utils.py::get_embedder`, `_mean_pool`, `embed` create query/document vectors.
- `rag/build_retrieval_index.py::main()` builds local FAISS index and aligned metadata.
- `rag/retrievers.py::Retriever`, `FaissRetriever`, `AzureSearchRetriever`, `make_retriever` form backend seam.
- `rag/build_prompts.py::parse_args`, `majority_vote_database`, `build_system_prompt`, `main` create frozen prompt records.
- Dependencies: files/JSON, scikit-learn, Torch/Transformers/Hugging Face model, FAISS or Azure Search SDK/identity, `schema_cards`, `run_manifest`.

### Preparation and serving trace

```mermaid
sequenceDiagram
  participant Ref as reference_queries.json
  participant Split as build_split.py
  participant Pool as few-shot pool
  participant Emb as embed_utils
  participant Idx as FAISS/Azure index
  participant Prompt as build_prompts.py
  participant Cards as schema_cards.build_cards
  participant Out as prompt JSON + manifest
  Ref->>Split: load cases
  Split->>Pool: stratified split, ID checks
  Pool->>Emb: embed questions
  Emb-->>Idx: normalized float32 vectors
  Idx->>Idx: build flat index or upload rows
  Prompt->>Prompt: load held-out cases + metadata
  loop each test question
    Prompt->>Emb: embed([question])
    Prompt->>Idx: search(question, qvec, K)
    Idx-->>Prompt: ordered row IDs/scores
    Prompt->>Prompt: choose DB via rank1/vote
    Prompt->>Cards: load cards once
    Cards-->>Prompt: selected schema fields/FK labels
    Prompt->>Out: persist examples, schema prompt, scores
  end
  Prompt->>Out: write provenance manifest
```

### Detailed contracts and configuration

- `build_split.py` reads `data/reference_queries.json`, uses `train_test_split(test_size=0.2, stratify=database, random_state=42)`, asserts ID uniqueness/disjointness and writes pool/test (`:40-89`). It does not test exact question-text overlap in this split function; the 23-db training preparation separately asserts question-text overlap (`prepare_data_23db.py:191-205`). Rare per-DB counts can make stratified split fail.
- `embed(texts: list[str]) -> np.ndarray` returns shape `(n,384)`, float32, L2-normalized vectors. It lazily loads Transformers model on first call (`embed_utils.py:21-57`). Tokenization truncates long input, attention mask used for mean pool. No batching-size limit/device selection/cache eviction is provided; `_model` and tokenizer remain process globals.
- `build_retrieval_index.py` embeds pool question strings only, creates `faiss.IndexFlatIP`, saves `fewshot.index`, and writes row-aligned JSON metadata with IDs, question, DB, complexity and normalized query (`:37-73`). Index and metadata are separate files; no atomic paired publication/checksum check at load time.
- `Retriever.search(question,qvec,k)` returns `(int row, float score)` sorted best-first (`retrievers.py:59-71`). FAISS lazily imports and loads a local index (`:74-88`). Search does not validate `k`, shape, dimensions, index/metadata count or FAISS `-1` sentinel.
- Azure settings are environment-first then `azure.env`; defaults index name `fewshot-exemplars`. `allow_identity=True` permits no key and chooses `DefaultAzureCredential`; key present means key-based auth (`retrievers.py:104-132,159-176`). Credentials are never copied into this report. Azure query explicit timeouts/retries are absent in this source.
- Azure vector uses exhaustive KNN. Vector mode returns `k`; hybrid/semantic use vector candidates `max(k,50)`, hybrid adds `search_text` and relies on Azure RRF, semantic adds semantic config. Semantic score uses reranker score; others use `@search.score`; all must return exactly `k` hits or throw (`retrievers.py:178-193`).
- `parse_args` defaults DB policy to vote, retriever to FAISS, K=10, FK notes included. It supports `--db-policy rank1|vote`, `--retriever`, and `--rerank`; rerank restricted to FAISS. `int(K)` is parsed but K positivity and presence of values after flags are not robustly validated (`build_prompts.py:121-175`).
- In `build_prompts.main`, index/retriever, metadata and schema cards load before per-test loop. A reranked arm maps exemplar IDs back to rows and retrieves candidate depth again to record cosine scores; missing case/exemplar keys fail the run (`:461-509`). Rank1 uses first neighbor’s database; vote calls `majority_vote_database`; all K examples still go into the prompt (`:512-525`).
- Output contract includes IDs, gold/predicted DB, DB-match bool, retrieved IDs/databases/scores, rerank label, complexity, and full `system_prompt`; manifest captures backend/policy/K/FK/card counts and retrieval accuracy (`:527-578`). Prompt output is overwritten as a direct JSON file, not atomically renamed. Stable FK copy is also written for canonical `rag_prompts.json` (`:579-586`).

### Schema-card actual behavior

`rag/schema_cards.py` has two data sources with important precedence:

1. Module import calls `_discover_collections()` against `database/mongodb` and enumerates `*.json` files (`:22-51`). This is import-time state. `field_types()` starts with keys from the first document (except `_id`), then resolves each field to the first non-null Python type observed across docs and appends `nullable` when any doc is `None` (`:105-127`). Fields absent from the first document are not added; heterogeneous types are not represented as a union.
2. If no local dumps exist, `build_cards()` reads committed `rag/schema_cards.json`; if neither source exists, it raises (`:130-162`). If some dump DBs exist, cards are built from all their local collections and the snapshot fills databases absent from local `COLLECTIONS` (`:164-219`). It fills missing databases, not missing collections inside an already-present database. Thus partial local dumps for a database can silently omit some snapshot collections.
3. `FK_EDGES` is static annotation data; comments state it only covers original six DBs (`:53-102`). FK/type relations are not inferred live from Atlas. Snapshot cards may lag current target DB.
4. Baseline prompt assembly has another fallback: for uncovered test DBs, `generate_baseline_mlx.build_schema_block()` extracts schema block text from recorded `rag_prompts.json` and reports source/coverage (`generate_baseline_mlx.py:159-213,244-263`). The RAG prompt builder itself uses `build_cards()` and `render_schema_block()` returns a header with zero collections when the selected DB has no cards (`build_prompts.py:398-414`).

**Operational consequence:** service `allowed_databases` is the set of DBs with at least one card. It does not validate full collection coverage or that cards are fresh. The RAG prompt can be incomplete for a DB that exists in the set but whose cards omit collections.

### Edge cases, failures, tests, questions

- First model load/download may fail offline; service Dockerfile aims to bake model files and set offline mode, but that image was not built in this review.
- Azure settings missing/invalid fails construction. Azure Search returning fewer than K rows raises. Search package/auth/network exceptions bubble to caller.
- Empty or undersized FAISS index can yield invalid IDs; `build_prompts.main` directly uses rows as metadata indices, and service `answer()` also directly indexes them. The Streamlit RAG path filters negative/out-of-range indices, so its behavior differs (`demo_ui/live_inference.py:270-273`).
- Index and metadata can drift because they are separate files. No startup manifest check confirms row count equality or hashes.
- Retriever scores have backend-specific meaning and should not be compared across modes as if common cosine; source labels `score_kind`.
- Tests: `tests/test_retrievers.py:40-102` covers CLI naming/options, invalid modes/settings precedence and fake FAISS order. It does not query remote Azure. Service tests check prompt equality against a recorded prompt for selected cases, not runtime model output.

Interview prompts: Why is row index the retriever interchange key? What assumptions make flat exact search appropriate? How would you deploy index + metadata consistently? What schema-card drift can remain undetected? How do you interpret Azure hybrid scores versus FAISS cosine? What happens when fewer than K neighbors exist?

## 3. Model Invocation and Generation Paths

### Shared hosted call

`rag/aoai_client.py::load_aoai_settings()` reads `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, optional API key from environment then `azure.env` (`:29-46`). It validates endpoint/deployment only. `AoaiClient` constructs OpenAI client with `max_retries=6`, `timeout=60`; if no key, lazily fetches Entra token and refreshes when expiry is under five minutes (`:49-82`). There is no lock around token/client refresh.

`complete(aoai,system_prompt,question,temperature=0,seed=42,max_tokens=300)` sends exactly system and user chat messages; extracts first choice content, applies `generation_utils.clean`, and returns raw output, finish reason, model, system fingerprint and token counts (`:85-103`). It does not check `finish_reason == 'length'`, empty response, missing choices or missing usage; those can raise or return a truncated/empty query for downstream handling.

`rag/generate_rag_aoai.py::main()` loads prompt JSON, optionally truncates cases, reloads checkpoint, calls `complete` per case, catches only `BadRequestError` (records empty query/error), saves each result, then writes manifest with prompt provenance/tokens/cost estimate (`:68-155`). Other errors abort the run. Output cost is an estimate from command-line price defaults, not provider invoice data. Checkpoint identity checks prompt-file path, not content hash.

### Local baseline

Entry: `generate_baseline_mlx.py::main()`; model constant is Qwen2.5-Coder 1.5B instruct bf16. It loads test cases, assembles one fixed multi-DB schema prompt, reports coverage, resumes by case ID, loads MLX model and generates each test question through chat template. `generate_with_logprobs` returns text plus confidence diagnostics; every case is saved to checkpoint; final manifest records schema coverage and decoding (`:105-156,216-263,283-380`).

Actual vs intended: the baseline is not told the intended database; it sees a broad schema prompt and must select collections from question text. Schema builder uses actual cards where available and prompt-file fallback where not; remaining coverage gaps are logged rather than necessarily blocking inference (`:244-263`). Checkpoint reuse is by ID only (`:266-281`), so an old result may survive prompt/model/source changes unless the operator selects a fresh output path. The script does not execute or validate the query during generation; later normalization/scoring is separate.

### Local RAG

Entry: `rag/generate_rag_mlx.py::main()` loads stored prompt records, enforces sample/temp compatibility, resumes from checkpoint, loads base model once, applies chat template and generates. Default is one greedy completion, max tokens 300; optional sampling stores all samples, normalized query equivalence, logprob fields, and picks modal normalized result with logprob tie-break (`:116-184,187-313`). Each case record retains prompt file, gold/predicted DB, complexity and generation fields; save happens per case (`:275-285`).

Checkpoint behavior checks `prompts_file`; mixed prompt source is refused. Old rows lacking prompt file are resumed with warning, not verified. Prompt path equality does not establish identical prompt content (`:85-107`). Non-generation exceptions abort the run. No test establishes actual MLX output consistency across package/hardware versions.

### Fine-tuned generation path

Entry `fine_tuning/prepare_data_23db.py::main()` reads pool and heldout, asserts no ID overlap and exact stripped question overlap, builds deterministic collision-aware groups, reuses baseline schema prompt builder per group, splits pool 90/10 stratified by DB, writes JSONL messages and a manifest with the exact prompts and DB-to-batch mapping (`:132-205,207-258,260-314`). The holdout file is read for leakage audit/count and not training examples.

`fine_tuning/generate_predictions_23db.py::main()` requires adapter directory and manifest; loads test records; `load_batch_prompts()` maps each batch prompt verbatim to its DB; missing test DB prompts fail; model+adapter loads once; each case uses its DB’s exact training prompt, then `clean()` and checkpoint (`:69-88,91-170`). Configured 1000-iteration run is `batch_size=2`, grad accumulation 2, gradient checkpointing, 16 LoRA layers, max sequence length 4096, learning rate 1e-5, rank 16/scale 2/dropout 0 (`lora_config_23db_1000iter.yaml:80-103`). These are config values, not proof that that exact training run was executed under current source.

**Important comparability difference:** fine-tuned generation assumes caller knows correct DB and picks its schema-batch prompt; baseline must infer DB from broad schema; RAG must infer DB from neighbor list. These arms do not solve precisely the same DB-selection problem.

### Model-path sequence diagram

```mermaid
sequenceDiagram
  participant Case as Held-out case
  participant Prompt as Prompt builder/manifest
  participant Model as MLX Qwen or Azure OpenAI
  participant Clean as clean/normalize
  participant Checkpoint as Result file
  participant Eval as Later evaluator
  Case->>Prompt: select baseline, RAG or DB batch context
  Prompt->>Model: chat-formatted system + user messages
  Model-->>Prompt: generated text and optional usage/logprobs
  Prompt->>Clean: remove fences/stop markers (arm-dependent)
  Clean-->>Checkpoint: generated query + metadata
  Prompt->>Checkpoint: persist after each case
  Checkpoint->>Eval: downstream normalization, safety, Atlas execution
```

Interview prompts: What does each arm know about the target DB? Why normalize in both generator and scorer in some paths? What if hosted response says finish reason `length`? What checkpoint invariants prevent stale result mixing? How is logprob agreement different from calibrated correctness confidence?

## 4. Query Normalization, Safety, Execution and Scoring

### Components and contracts

- `normalize.py::_DialectFixer` rewrites selected syntax in a parsed Python expression; `normalize(query)` strips, parses in `eval` mode, unwraps a single outer `list(...)`, visits/fixes AST and `ast.unparse`s it. Syntax errors are left mostly intact after whitespace collapse so the guard can reject them (`:37-109`). It is not a parser for arbitrary Mongo shell grammar.
- `evaluation/execute_queries.py::check_query_is_safe(query) -> (bool, reason)` parses AST. It rejects private attrs, `.client/.database/.collection`, unsupported called methods, unexpected names and arithmetic except `+ - /`; then rejects forbidden operators/nonliteral dict keys/dict constructor and checks top-level literal aggregate stages (`:101-230`).
- `safe_eval_query(query,db)` re-runs the check and calls `eval(query)` (`:233-237`). Offline evaluation runs it with Python’s normal eval globals/builtins; AST name restrictions are relied on. Service uses its own `eval` call with `__builtins__={}` and an explicit small locals map (`service/pipeline.py:144-148`).
- `materialize_result`: scalar preserved, `None -> []`, dict -> `[dict]`, lists preserved, cursor/iterable materialized via `list` (`:253-293`). `to_json_safe` recursively stringifies ObjectId and ISO-formats date/datetime (`:295-308`).
- `results_match`: recursively canonicalizes dicts/lists, ignores row order, compares exact structures first, then allows same-cardinality dict rows with equal sorted value sets after stripping only null `_id` (`:315-389`).
- `run_model`: missing DB records SKIPPED; otherwise selects DB and executes; query/serialization exceptions become FAIL; successful execution with missing gold gets `execution_accuracy=None`; otherwise compares result; writes records and summary (`:402-479`). `PASS` means query ran, not that answer is correct.

### Guard/execution sequence

```mermaid
sequenceDiagram
  participant Text as Model query text
  participant Norm as normalize
  participant AST as check_query_is_safe
  participant Eval as eval call
  participant DB as Mongo database handle
  participant Mat as materialize/to_json_safe
  participant Gold as results_match/gold result
  Text->>Norm: strip, parse and rewrite known dialect forms
  Norm-->>AST: normalized expression
  AST->>AST: parse, validate names/methods/attributes/operators
  AST->>AST: inspect literal dict keys and aggregate stage keys
  alt rejected or syntax invalid
    AST-->>Gold: reject / mark FAIL or unsafe
  else accepted
    AST-->>Eval: permit expression evaluation
    Eval->>DB: read through selected db handle
    DB-->>Eval: cursor/scalar/document or exception
    Eval->>Mat: materialize cursor and convert BSON types
    Mat-->>Gold: JSON-safe result
    Gold->>Gold: exact canonical match, then tolerant value-only tier
    Gold-->>Text: correctness bool/status
  end
```

### Edge cases and false-positive surface

- Dynamic dict keys, `**` unpacking, `dict(...)`, and known forbidden operators are rejected because the guard cannot statically inspect their final Mongo operator keys. Pipeline-stage allowlist only walks literal top-level stages in a literal list; separate forbidden-operator walk is recursive. Not every Mongo operator/resource-cost pattern is comprehensively blocked.
- Stage allowlisting restricts writes such as `$out`/`$merge` and server-side JS operators, while some read-only but expensive stages and joins remain possible. `socketTimeoutMS` may stop a network operation but not pure Python CPU/memory work; arithmetic restrictions target some local blowups, not all resource consumption.
- Guard is syntactic. It cannot determine whether an allowed query is semantically correct, cheap, or within the intended dataset scope. The DB credential must remain read-only and scoped independently.
- `results_match`’s tier-two key-name-insensitive match can equate rows whose field labels differ but values match. It requires equal row counts and compares sorted value tuples, but still discards field-to-value association. Audit tooling exists (`evaluation/audit_false_positives.py`), but no fresh false-positive adjudication was performed here.
- Sorting result rows away is useful for order-insensitive queries but can hide wrong order when question semantics require ordered output. Gold/result shape and query `$sort` semantics need to be interpreted; the matcher itself does not inspect question intent.
- Normalizer can remove outer `list(...)` even when it might represent intentional Python list construction, and `ast.unparse` can alter formatting. Syntax parse failures are not repaired.
- Offline evaluator materializes full cursor output; FastAPI caps rows. Therefore offline score and service response can diverge for result sets over `MAX_ROWS`, and an execution result marked truncated is not directly comparable to full gold.

### Relevant tests and interview prompts

`tests/test_scoring.py` covers canonicalization, row/key ordering, null `_id`, key-tolerant matching, normalizer cases, guard cases, BSON conversion and `find_one` materialization. `tests/test_query_safety.py` covers allowed known queries, writes/JS, nonliteral pipeline patterns, backreferences, arithmetic and syntax failure. Tests were not run in this review.

Interview prompts: Why is query safety split across AST names, method calls and literal dict operators? What defense remains if the checker has an undiscovered bypass? What does `PASS` mean in evaluator output? Which queries can be falsely credited by value-only matching? How would server-side query time/memory be bounded? Why does result-order-insensitive comparison need care?

## 5. Streamlit Live Inference and Optional Atlas Execution

### Entry point and flow

Entry `streamlit run demo_ui/app.py`; app renders curated, compare-all, live and Azure tabs (`demo_ui/app.py:294-319`). Curated examples load from `curated_examples.py` and do no runtime inference. Live tab calls `demo_ui/live_inference.py` methods after a button click (`app.py:130-208`).

```mermaid
sequenceDiagram
  participant User
  participant UI as Streamlit app
  participant Live as live_inference
  participant Cache as Model/index caches
  participant MLX
  participant Guard as normalize + safety
  participant Atlas
  User->>UI: choose arm, question, intended DB
  UI->>Live: run_baseline / run_rag / run_finetuned
  Live->>Cache: get cached model/assets or load
  Live->>MLX: generate(system prompt, question)
  MLX-->>Live: query string
  Live-->>UI: generated query
  opt User checked execute-against-Atlas box
    UI->>Live: execute_against_atlas(query, database)
    Live->>Live: database allowlist, normalize, AST policy
    Live->>Atlas: safe_eval_query on one selected database
    Atlas-->>Live: result/error
    Live->>Live: materialize + JSON-safe conversion
    Live-->>UI: PASS/FAIL result payload
  end
  UI-->>User: show query, result and selected stored/gold view
```

### Contracts, state and divergences

- `run_baseline(question,database,max_tokens)` does not use `database` to narrow prompt; database is returned as intended/reference UI field. It constructs and caches the multi-DB baseline prompt once (`live_inference.py:168-228`).
- `run_rag(question,database,top_k,max_tokens)` checks FAISS index/metadata files; loads index, metadata, schema cards once into `_RAG_CACHE`; embeds question, FAISS searches, filters negative/out-of-range IDs, selects majority vote (fallback to caller DB only if no neighbors), builds RAG prompt and calls base Qwen (`:234-284`). This demo path uses majority vote regardless of service’s rank1 default. It logs a prefix of the raw question during model call (`:152-162`) and optional execution logs query prefix (`:343-344`), unlike API logger’s hash-only convention.
- `run_finetuned(question,database,variant,max_tokens)` validates variant and DB membership for 23-db adapters, selects exact DB batch prompt from manifest, loads adapter-specific model cache and generates (`:287-311`). It trusts user-entered database as the correct prompt selector; wrong DB can bias output.
- `_get_model` caches `(model,tokenizer)` by adapter path and raises a user-visible `ModelUnavailable` for missing MLX or adapter path (`:113-149`). Local MLX model hardware/platform dependency remains.
- `_get_atlas_client` caches one MongoClient per process (`:314-324`). `execute_against_atlas` validates entered DB against `known_databases`, refuses empty allowlist, normalizes then uses `safe_eval_query`, materializes BSON result and catches all exceptions into `{status:'FAIL', error:...}` (`:327-404`). DB check is before selecting client DB; raw query is logged at truncated length.
- Unlike FastAPI, the demo’s execution goes through `safe_eval_query` and its eval environment; no API key, rate limiter, row cap, request ID, or model-stage instrumentation is present in this code. The UI comments warn Streamlit binds interfaces by default; actual network exposure is environment dependent.
- RAG generation itself does not guard query before showing it; guard runs only when the user opts into execution. The returned query is still user-visible text.

Tests: no demo-specific tests were found. Existing service safety tests do not directly cover the Streamlit call path.

Interview prompts: Why is curated mode safer for a live defense demo? Does user-entered DB affect each arm equally? What differs between demo RAG and service RAG? Where is the model cached? What sensitive information can enter logs? What happens when a query is generated but execution is disabled?

## 6. Cross-Component Configuration and Failure Matrix

| Setting/input | Read at | Default/validation | Invalid/missing behavior |
|---|---|---|---|
| `SERVICE_API_KEY` | `service.app.create_app` | Required/nonempty | App construction refuses startup. |
| `MAX_QUESTION_CHARS` | `create_app` | 500, integer parse only | Bad integer fails startup; nonpositive values not rejected and can reject every nonempty question. |
| `RATE_LIMIT_PER_MIN` | `create_app` | 10, integer parse only | Bad integer fails startup; zero/negative denies all. State is process-local. |
| `RETRIEVER` | `build_pipeline_from_env` | `azure-vector` | Unknown name raises startup error; `faiss`, `azure-vector`, `azure-hybrid`, `azure-semantic` accepted by branch/helper. |
| Azure Search settings | `load_azure_settings` global env then `azure.env` | index default `fewshot-exemplars`; endpoint required; query key required unless identity allowed | Missing settings raise; actual cloud auth not verified. |
| Azure OpenAI settings | `load_aoai_settings` global env then `azure.env` | endpoint+deployment required; key optional | Missing endpoint/deployment raises; client errors propagate. |
| `DB_POLICY` | pipeline factory | `rank1` | constructor rejects any value other than rank1/vote. |
| `TOP_K` | pipeline factory | 10 | Integer parse only; no positive range check; retriever/empty index edge cases follow. |
| `MAX_ROWS` | pipeline factory | 50 | Integer parse only; no positive range check; invalid negative is caught as an execution error if `islice` rejects it. |
| `MONGO_SOCKET_TIMEOUT_MS` | pipeline factory → `atlas_env.connect` | 15000 in service | Integer parse/connect startup; not a server-side per-query execution limit. |
| `MONGODB_URI` | `atlas_env.connect` | process env then `atlas-credentials.env` | Missing URI/file or failed ping raises during startup/connection. Credentials intentionally not read for this review. |
| Model/index files | generators, demo, service | paths/constants | Missing file/model causes startup or arm failure; paired index/metadata integrity not checked uniformly. |

## 7. Component Sequence: Offline Evaluation and Side Effects

`evaluation/execute_queries.py` entry `__main__` loads gold and prediction files, opens Atlas connection, calls `run_model` for each model, and writes result JSON (`:486-523`). `run_model` executes cases sequentially, not concurrently; each case selects `client[database]`. Side effects are database reads and direct output-file writes. The code catches each case exception and continues; missing DB is SKIPPED; no gold row produces successful execution with unknown accuracy; output files overwrite existing files (`:402-479`). `atlas_env.connect` performs a ping before returning a client, so database reachability is checked at connection time (`atlas_env.py:80-109`).

```mermaid
sequenceDiagram
  participant CLI
  participant Runner as run_model
  participant Guard as safe_eval_query
  participant Atlas
  participant Mat as materialize/to_json_safe
  participant Compare as results_match
  participant File as output JSON
  CLI->>Runner: client, model label, prediction input, gold map
  Runner->>Runner: load all cases; iterate sequentially
  Runner->>Guard: normalize not done here; input is normalized_query
  Guard-->>Runner: reject or eval expression
  Runner->>Atlas: selected database read
  Atlas-->>Runner: result or exception
  Runner->>Mat: materialize + convert BSON
  Runner->>Compare: compare with gold if present
  Compare-->>Runner: true/false; no gold -> null
  Runner->>File: write all case outcomes and summary
```

`execute_queries.py` does not itself call `normalize()` in `run_model`; it assumes input file already has `normalized_query`. The demo explicitly normalizes before its execution path. This precondition is easy to violate when calling `run_model` with an arbitrary file.

## 8. Component-Specific Interview Questions

1. The API uses sync functions inside FastAPI: what concurrency does that give, and where does it stop scaling?
2. How do the different `env` loading paths affect unit-test isolation and production configuration?
3. What must be true about `cards_by_db` before `RagPipeline` can safely accept a retrieval result?
4. What failure happens if Azure Search returns fewer than `top_k` hits?
5. Why can a FAISS `-1` index be dangerous when Python indexes a list?
6. Why does the service guard after generation rather than validate the DB before the model call?
7. Which component owns normalization: generator, pipeline, evaluator, or caller? What breaks if it is skipped?
8. What security boundary is provided by a Python AST allowlist, and what boundary must Atlas enforce?
9. How would you change result matching to tolerate column aliases without discarding field/value association?
10. How do result caps alter answer correctness and the shape of an API contract?
11. Why does fine-tuned inference need a caller-supplied DB while RAG predicts a DB?
12. What evidence is required before calling the recorded Azure service “deployed” today?

## Review Summary

Deep traces cover the request-serving pipeline, retrieval/prompt path, schema-card behavior, model generation arms, query guard/execution/scoring, fine-tuning data/prompt handoff, Streamlit live path, and offline scoring side effects. The source is sufficiently mapped to explain the principal control/data path and its local contracts. Remaining work is external acceptance, adversarial/runtime verification, performance testing, and deeper review of secondary analysis/notebook internals. See the ledger at the top for exact boundaries.
