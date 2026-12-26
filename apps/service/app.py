# FastAPI front end for the served RAG pipeline (docs/AZURE-PLAN.md, Phase 5).
#
#   GET  /healthz                         liveness + configuration, no auth, no external calls
#   POST /query  {"question", "execute"}  header x-api-key; returns database, query, rows, latency
#
#   uvicorn --app-dir apps service.app:app --host 0.0.0.0 --port 8000
#
# Configuration is environment only (Container Apps sets it; locally, export it
# or rely on azure.env / atlas-credentials.env for the Azure/Atlas parts):
#   SERVICE_API_KEY        required; requests without it get 401
#   GENERATOR              azure (default, gpt-4o) | hosted (Groq and/or Gemini)
#   HOSTED_MODELS          for hosted: main model first, then backups, e.g.
#                          groq:openai/gpt-oss-120b,gemini:gemini-3.8-flash
#   GROQ_API_KEY / GEMINI_API_KEY   for the providers in HOSTED_MODELS
#   RETRIEVER              azure-vector (default) | azure-hybrid | faiss
#   DB_POLICY              rank1 (default, best measured) | vote
#   TOP_K / MAX_ROWS       10 / 50
#   MAX_QUESTION_CHARS     500
#   RATE_LIMIT_PER_MIN     10, per client IP
#   DAILY_LIMIT            80, all callers together; keep it below the model's free daily quota.
#                          The count starts again when the service restarts
#   CLIENT_IP_HEADER       header holding the caller's address, set by the proxy in front, e.g.
#                          cf-connecting-ip behind Cloudflare. Unset: the connecting address
#   LANGFUSE_* / GRAFANA_*  optional monitoring, see monitoring.py
#   MONITORING_ENV         local (default) | server: a label in both tools
#
# Logging convention of this repo: never the raw question or prompt -- a
# sha256 prefix identifies a request across logs without storing its text.
# Langfuse, when it is set up, does get the question: that is its purpose.

import hashlib
import hmac
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from nl2mongo.rag.hosted_client import ModelsUnavailable
from service.monitoring import Monitoring

log = logging.getLogger("service")


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    execute: bool = True


class FixedWindowLimiter:
    """N requests per client per 60-second window.

    PLACEHOLDER. docs/AZURE-PLAN.md reserves the rate limiter for Tarun's own
    token bucket (dsa-design-drill, exercise 05). This fixed window is here
    only so the endpoint is never deployed unlimited; swap it for the token
    bucket, keeping the allow(key) -> bool interface."""

    def __init__(self, limit: int, window_s: float = 60.0, clock=time.monotonic):
        self.limit, self.window_s, self.clock = limit, window_s, clock
        self._counts: dict = defaultdict(lambda: [0.0, 0])
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            start, n = self._counts[key]
            if now - start >= self.window_s:
                self._counts[key] = [now, 1]
                return True
            if n < self.limit:
                self._counts[key][1] = n + 1
                return True
            return False

    def used(self, key: str) -> int:
        with self._lock:
            start, n = self._counts[key]
            return n if self.clock() - start < self.window_s else 0


class RecentAnswers:
    """Good answers from this process, so a repeated question costs no model quota.
    The sample databases do not change, so an answer stays right."""

    def __init__(self, size: int = 500):
        self.size, self._kept, self._lock = size, OrderedDict(), threading.Lock()

    @staticmethod
    def _key(question: str, execute: bool):
        return " ".join(question.split()), execute  # capitals stay: they can matter in names

    def get(self, question: str, execute: bool):
        with self._lock:
            return self._kept.get(self._key(question, execute))

    def keep(self, question: str, execute: bool, answer: dict):
        if not answer["safe"] or answer["error"]:
            return  # asking again may go better
        with self._lock:
            self._kept[self._key(question, execute)] = answer
            if len(self._kept) > self.size:
                self._kept.popitem(last=False)


def client_ip(request: Request, header: str | None) -> str:
    """The caller's address. Only the configured header is believed: a caller can
    send any other one, such as X-Forwarded-For, and pretend to be many people."""
    named = request.headers.get(header) if header else None
    return named or (request.client.host if request.client else "unknown")


def create_app(pipeline=None, env: dict | None = None) -> FastAPI:
    env = dict(os.environ if env is None else env)
    api_key = env.get("SERVICE_API_KEY")
    if not api_key:
        raise RuntimeError("SERVICE_API_KEY is not set -- refusing to start an unauthenticated endpoint")
    max_chars = int(env.get("MAX_QUESTION_CHARS", "500"))
    limiter = FixedWindowLimiter(int(env.get("RATE_LIMIT_PER_MIN", "10")))
    daily = FixedWindowLimiter(int(env.get("DAILY_LIMIT", "80")), window_s=24 * 60 * 60)
    ip_header = env.get("CLIENT_IP_HEADER")
    recent = RecentAnswers()

    def database_up() -> bool | None:
        mongo = getattr(app.state.pipeline, "mongo", None)
        if mongo is None:
            return None  # still starting
        try:
            mongo.admin.command("ping")
            return True
        except Exception:  # noqa: BLE001 -- any failure means the same here
            return False

    monitoring = Monitoring(env, lambda: daily.used("everyone"), daily.limit, database_up)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.pipeline is None:
            from service.pipeline import build_pipeline_from_env  # noqa: PLC0415

            t0 = time.perf_counter()
            app.state.pipeline = build_pipeline_from_env(env)
            log.info("pipeline ready in %.1fs", time.perf_counter() - t0)
        yield
        monitoring.close()

    app = FastAPI(title="Capstone NL-to-PyMongo RAG", lifespan=lifespan)
    app.state.pipeline = pipeline

    @app.get("/healthz")
    def healthz():
        p = app.state.pipeline
        return {
            "status": "ok" if p is not None else "starting",
            "db_policy": getattr(p, "db_policy", None),
            "top_k": getattr(p, "top_k", None),
            "retriever": getattr(getattr(p, "retriever", None), "name", None),
            "n_databases": len(getattr(p, "allowed_databases", ())),
        }

    @app.post("/query")
    def query(body: QueryRequest, request: Request, x_api_key: str | None = Header(default=None)):
        # A sync def endpoint runs in FastAPI's threadpool, so a slow model or
        # Atlas call never blocks the event loop.
        if not x_api_key or not hmac.compare_digest(x_api_key, api_key):
            raise HTTPException(status_code=401, detail="missing or invalid x-api-key")
        if len(body.question) > max_chars:
            raise HTTPException(status_code=400, detail=f"question longer than {max_chars} characters")
        if not limiter.allow(client_ip(request, ip_header)):
            monitoring.count("visitor_limit")
            raise HTTPException(status_code=429, detail="rate limit exceeded")

        request_id = uuid.uuid4().hex[:12]
        qhash = hashlib.sha256(body.question.encode("utf-8")).hexdigest()[:16]
        saved = recent.get(body.question, body.execute)
        if saved:
            log.info("request=%s q_sha256=%s saved answer", request_id, qhash)
            monitoring.count("saved_answer", saved["model"])
            return {"request_id": request_id, "question_sha256": qhash, **saved, "cached": True}
        if not daily.allow("everyone"):
            monitoring.count("daily_limit")
            raise HTTPException(status_code=429, detail="the daily limit for this demo is used up; "
                                                        "try again tomorrow")
        try:
            ans = app.state.pipeline.answer(body.question, execute=body.execute)
        except ModelsUnavailable as exc:
            log.warning("request=%s q_sha256=%s no model available", request_id, qhash)
            monitoring.failed(request_id, body.question, "no_model")
            raise HTTPException(status_code=503, detail="the free model quota is used up or the model is down; "
                                                        "try again later") from exc
        except Exception as exc:
            log.error("request=%s q_sha256=%s failed: %s", request_id, qhash, type(exc).__name__)
            monitoring.failed(request_id, body.question, "service_error")
            raise
        log.info("request=%s q_sha256=%s db=%s safe=%s rows=%s error=%s latency_ms=%s",
                 request_id, qhash, ans.database, ans.safe, ans.row_count,
                 bool(ans.error), ans.latency_ms)
        monitoring.answered(request_id, body.question, ans)
        recent.keep(body.question, body.execute, ans.__dict__)
        return {"request_id": request_id, "question_sha256": qhash, **ans.__dict__, "cached": False}

    return app


def _app_from_environment():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s %(message)s")
    return create_app()


# `uvicorn --app-dir apps service.app:app` -- built lazily so importing this module in tests
# (which call create_app directly) doesn't require SERVICE_API_KEY.
def __getattr__(name):
    if name == "app":
        globals()["app"] = _app_from_environment()
        return globals()["app"]
    raise AttributeError(name)
