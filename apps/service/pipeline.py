# The served RAG pipeline (docs/AZURE-PLAN.md, Phase 5).
#
#   question -> embed -> retrieve top-K -> pick database -> build prompt
#            -> generate -> normalize -> AST guard -> execute (read-only) -> rows
#
# IMPORT, DON'T COPY. Every step is the benchmark's own code: embed_utils.embed,
# nl2mongo.rag.retrievers, build_prompts.majority_vote_database / build_system_prompt,
# nl2mongo.rag.aoai_client.complete (the G1 call), normalize.normalize, and
# nl2mongo.evaluation.execute_queries' guard. GENERATOR=hosted swaps in Groq or Gemini
# (nl2mongo.rag.hosted_client), not yet measured. The configuration served by default is the
# best one measured: gpt-4o + rank-1 database policy (212/304,
# docs/FINDING-azure-generator.md §3.1).
#
# Everything is built ONCE (build_pipeline_from_env, at startup) and every
# external dependency is injected, so tests run it with fakes and no network.
#
# SAFETY, in the order it applies (the endpoint eval()s model output):
#   1. The database is the one retrieval predicted, and must be in the
#      allowlist of this project's 23 databases. An empty allowlist refuses
#      startup (it used to mean "allow everything" in the demo).
#   2. normalize() then check_query_is_safe() -- the AST allowlist, which also
#      rejects .client/.database back-references and * ** % << arithmetic.
#   3. Execution against ONE database handle, with a short socket timeout, and
#      at most max_rows rows pulled from any cursor (never materialized whole).
#   4. The Atlas user in production is READ-ONLY (docs/AZURE-PLAN.md, Security).

import contextlib
import io
import itertools
import json
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Callable


# build_prompts pulls in embed_utils (torch) first -- the import-order rule of
# src/nl2mongo/rag/build_prompts.py still applies to anything that later loads faiss.
from nl2mongo.rag.build_prompts import build_system_prompt, majority_vote_database  # noqa: E402
from nl2mongo.evaluation.execute_queries import check_query_is_safe, to_json_safe  # noqa: E402
from nl2mongo.normalize import normalize  # noqa: E402
from nl2mongo.paths import RETRIEVAL  # noqa: E402

log = logging.getLogger("service")

DB_POLICIES = ("rank1", "vote")
# Most rows a query may load into memory at once, as sorted(...) or len(list(...)) do.
MAX_LOADED = 10_000


class TooManyRows(RuntimeError):
    pass


def load_rows(rows=()) -> list:
    """list(), but it stops instead of filling the memory."""
    loaded = list(itertools.islice(iter(rows), MAX_LOADED + 1))
    if len(loaded) > MAX_LOADED:
        raise TooManyRows
    return loaded


def sort_rows(rows, **options) -> list:
    return sorted(load_rows(rows), **options)


def sendable(value):
    """to_json_safe() leaves some database values that JSON cannot hold, such as
    Decimal128 and NaN. Send those as text instead of failing the whole answer."""
    if isinstance(value, dict):
        return {str(k): sendable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sendable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


@dataclass
class Answer:
    database: str
    db_policy: str
    retrieved_ids: list
    query: str = ""
    safe: bool = False
    rejected_reason: str | None = None
    rows: list | int | float | str | bool | None = None
    row_count: int | None = None
    truncated: bool = False
    error: str | None = None
    model: str | None = None
    tokens: dict = field(default_factory=dict)
    latency_ms: dict = field(default_factory=dict)


def take_rows(result, max_rows: int):
    """At most max_rows rows from whatever the query returned, without
    materializing a whole cursor. Returns (rows, truncated). Mirrors
    execute_queries.materialize_result's shape rules (find_one's dict -> [dict],
    None -> []), but never calls list() on an unbounded iterable."""
    if isinstance(result, (int, float, str, bool)):
        return result, False
    if result is None:
        return [], False
    if isinstance(result, dict):
        return [result], False
    head = list(itertools.islice(iter(result), max_rows + 1))
    return head[:max_rows], len(head) > max_rows


class _Timer:
    def __init__(self, latency: dict, tracer):
        self.latency, self.tracer = latency, tracer

    @contextlib.contextmanager
    def stage(self, name: str):
        span_cm = self.tracer.start_as_current_span(name) if self.tracer else contextlib.nullcontext()
        t0 = time.perf_counter()
        with span_cm:
            try:
                yield
            finally:
                self.latency[name] = round((time.perf_counter() - t0) * 1000, 1)


class RagPipeline:
    def __init__(self, *, embed: Callable, retriever, metadata: list[dict], cards_by_db: dict,
                 generate: Callable, mongo_client, db_policy: str = "rank1", top_k: int = 10,
                 max_rows: int = 50, tracer=None):
        if db_policy not in DB_POLICIES:
            raise ValueError(f"db_policy must be one of {DB_POLICIES}")
        self.allowed_databases = frozenset(cards_by_db)
        if not self.allowed_databases:
            # Fail closed: without an allowlist there is nothing to check the
            # predicted database against, so nothing may be executed.
            raise RuntimeError("no schema cards loaded -- refusing to start without a database allowlist")
        self.embed, self.retriever, self.metadata = embed, retriever, metadata
        self.cards_by_db, self.generate, self.mongo = cards_by_db, generate, mongo_client
        self.db_policy, self.top_k, self.max_rows, self.tracer = db_policy, top_k, max_rows, tracer

    def answer(self, question: str, execute: bool = True) -> Answer:
        latency: dict = {}
        timer = _Timer(latency, self.tracer)
        t_total = time.perf_counter()

        with timer.stage("embed"):
            qvec = self.embed([question])
        with timer.stage("retrieve"):
            hits = self.retriever.search(question, qvec, self.top_k)
        neighbors = [self.metadata[r] for r, _ in hits]
        dbs = [n["database"] for n in neighbors]
        database = dbs[0] if self.db_policy == "rank1" else majority_vote_database(dbs)
        ans = Answer(database=database, db_policy=self.db_policy,
                     retrieved_ids=[n["id"] for n in neighbors], latency_ms=latency)

        system_prompt = build_system_prompt(neighbors, database, self.cards_by_db, include_fk=True)
        with timer.stage("generate"):
            gen = self.generate(system_prompt, question)
        ans.model = gen.get("model")
        ans.tokens = {k: gen.get(k) for k in ("prompt_tokens", "completion_tokens")}

        with timer.stage("guard"):
            with contextlib.redirect_stdout(io.StringIO()):  # normalize() prints the query; keep it out of logs
                ans.query = normalize(gen["generated_query"]) if gen["generated_query"] else ""
            ok, reason = check_query_is_safe(ans.query) if ans.query else (False, "empty generation")
            if ok and database not in self.allowed_databases:
                ok, reason = False, f"database {database!r} not in allowlist"
            ans.safe, ans.rejected_reason = ok, (None if ok else reason)

        if ans.safe and execute:
            with timer.stage("execute"):
                try:
                    db = self.mongo[database]  # the ONLY name eval() can reach besides builtins it may call
                    result = eval(ans.query, {"__builtins__": {}}, {  # noqa: S307  guarded above
                        "db": db, "None": None, "True": True, "False": False,
                        "len": len, "sorted": sort_rows, "list": load_rows, "dict": dict,
                    })
                    rows, ans.truncated = take_rows(result, self.max_rows)
                    ans.rows = sendable(to_json_safe(rows))
                    ans.row_count = len(rows) if isinstance(rows, list) else None
                except TooManyRows:
                    ans.error = f"the query reads more than {MAX_LOADED} rows at once"
                except Exception as exc:  # noqa: BLE001 -- surface any failure as data, not a 500
                    # The full text can name hosts, users or parts of the question, so it is
                    # neither returned nor logged.
                    log.warning("query failed: %s code=%s", type(exc).__name__, getattr(exc, "code", None))
                    ans.error = "the database could not run this query"

        latency["total"] = round((time.perf_counter() - t_total) * 1000, 1)
        return ans


def build_generator(env: dict) -> Callable:
    """GENERATOR=azure is the measured gpt-4o call; hosted is Groq and/or Gemini."""
    name = env.get("GENERATOR", "azure")
    if name == "azure":
        from nl2mongo.rag.aoai_client import AoaiClient, complete, load_aoai_settings  # noqa: PLC0415

        aoai = AoaiClient(load_aoai_settings())
        return lambda system_prompt, question: complete(aoai, system_prompt, question)
    if name == "hosted":
        from nl2mongo.rag.hosted_client import HostedClient, parse_models  # noqa: PLC0415

        return HostedClient(parse_models(env.get("HOSTED_MODELS", "")), env).complete
    raise ValueError(f"unknown GENERATOR {name!r}")


def build_pipeline_from_env(env: dict, tracer=None) -> RagPipeline:
    """Production wiring. Heavy imports stay here so tests never pay for them."""
    from nl2mongo.atlas_env import connect  # noqa: PLC0415
    from nl2mongo.rag.embed_utils import embed, get_embedder  # noqa: PLC0415
    from nl2mongo.rag.retrievers import AzureSearchRetriever, AZURE_MODES, FaissRetriever, load_azure_settings  # noqa: PLC0415
    from nl2mongo.rag.schema_cards import build_cards  # noqa: PLC0415

    generate = build_generator(env)  # first, so a missing key fails at once
    get_embedder()  # load MiniLM now, not on the first request
    metadata = json.loads((RETRIEVAL / "fewshot_metadata.json").read_text(encoding="utf-8"))
    cards_by_db: dict = {}
    for card in build_cards():
        cards_by_db.setdefault(card["database"], []).append(card)

    retriever_name = env.get("RETRIEVER", "azure-vector")
    if retriever_name == "faiss":
        retriever = FaissRetriever()
    elif retriever_name in AZURE_MODES:
        retriever = AzureSearchRetriever(AZURE_MODES[retriever_name][0],
                                         settings=load_azure_settings(allow_identity=True))
    else:
        raise ValueError(f"unknown RETRIEVER {retriever_name!r}")

    mongo = connect(socket_timeout_ms=int(env.get("MONGO_SOCKET_TIMEOUT_MS", "15000")), verbose=False)

    return RagPipeline(
        embed=embed, retriever=retriever, metadata=metadata, cards_by_db=cards_by_db,
        generate=generate,
        mongo_client=mongo, db_policy=env.get("DB_POLICY", "rank1"),
        top_k=int(env.get("TOP_K", "10")), max_rows=int(env.get("MAX_ROWS", "50")), tracer=tracer,
    )
