"""Shows what the service is doing, in two free online tools. Each is off until its settings exist.

    Langfuse   one trace per question: question, query, model, tokens, time of each step
    Grafana    counts, speed, daily limit, database up or down, and the service's own log lines

Database rows, visitor addresses and keys are sent to neither. Grafana never gets the question,
only its fingerprint. Sending happens in the background: if a tool is down, answers still work.
"""

import base64
import json
import logging
import time

LANGFUSE = ("LANGFUSE_BASE_URL", "LANGFUSE_PROJECT_ID", "LANGFUSE_SECRET_KEY")
GRAFANA = ("GRAFANA_OTLP_ENDPOINT", "GRAFANA_INSTANCE_ID", "GRAFANA_TOKEN")
LOGGERS = ("service", "rag.hosted_client")  # neither writes a question
STEPS = {"embed": "embedding", "retrieve": "retriever", "generate": "generation", "guard": "guardrail",
         "execute": "tool"}  # in the order they run; the values are Langfuse's names
SECONDS = (0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 30, 60)


def _settings(env: dict, names: tuple) -> list | None:
    values = [env.get(n) for n in names]
    if not any(values):
        return None
    if not all(values):
        raise RuntimeError(f"monitoring settings missing: {[n for n, v in zip(names, values) if not v]}")
    return values


def outcome_of(ans) -> str:
    if not ans.safe:
        return "query_rejected"
    return "database_error" if ans.error else "answered"


class _SendLogs(logging.Handler):
    def __init__(self, logger):
        super().__init__(logging.INFO)
        self.logger = logger

    def emit(self, record):
        # Only the message: an exception's text can name hosts or users.
        self.logger.emit(timestamp=int(record.created * 1e9), severity_text=record.levelname,
                         body=record.getMessage(), attributes={"logger": record.name})


class Monitoring:
    def __init__(self, env: dict, limit_used=lambda: 0, limit: int = 0, database_up=lambda: None):
        self._tracer = self._questions = None
        self._closers = []
        langfuse, grafana = _settings(env, LANGFUSE), _settings(env, GRAFANA)
        if not (langfuse or grafana):
            return
        from opentelemetry.sdk.resources import Resource  # noqa: PLC0415

        where = env.get("MONITORING_ENV") or "local"
        resource = Resource.create({"service.name": "nl2mongo", "deployment.environment.name": where})
        if langfuse:
            self._start_langfuse(resource, *langfuse)
        if grafana:
            self._start_grafana(resource, *grafana, limit_used, limit, database_up)

    def _start_langfuse(self, resource, url, project, secret):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter  # noqa: PLC0415
        from opentelemetry.sdk.trace import TracerProvider  # noqa: PLC0415
        from opentelemetry.sdk.trace.export import BatchSpanProcessor  # noqa: PLC0415

        provider = TracerProvider(resource=resource, shutdown_on_exit=False)
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(
            endpoint=url.rstrip("/") + "/api/public/otel/v1/traces", timeout=10,
            headers={"Authorization": f"Bearer {secret}", "langfuse-project-id": project,
                     "x-langfuse-ingestion-version": "4"})))
        self._tracer = provider.get_tracer("nl2mongo")
        self._closers.append(provider.shutdown)

    def _start_grafana(self, resource, url, instance, token, limit_used, limit, database_up):
        from opentelemetry.exporter.otlp.proto.http.log_exporter import OTLPLogExporter  # noqa: PLC0415
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter  # noqa: PLC0415
        from opentelemetry.metrics import Observation  # noqa: PLC0415
        from opentelemetry.sdk.logs import LoggerProvider  # noqa: PLC0415
        from opentelemetry.sdk.logs.export import BatchLogRecordProcessor  # noqa: PLC0415
        from opentelemetry.sdk.metrics import MeterProvider  # noqa: PLC0415
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader  # noqa: PLC0415

        login = base64.b64encode(f"{instance}:{token}".encode()).decode()
        send = {"headers": {"Authorization": f"Basic {login}"}, "timeout": 10}
        url = url.rstrip("/")

        meters = MeterProvider(resource=resource, shutdown_on_exit=False, metric_readers=[
            PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=url + "/v1/metrics", **send), 60_000)])
        meter = meters.get_meter("nl2mongo")
        self._questions = meter.create_counter("nl2mongo.questions")
        self._tokens = meter.create_counter("nl2mongo.tokens")
        self._seconds = meter.create_histogram("nl2mongo.duration", unit="s",
                                               explicit_bucket_boundaries_advisory=SECONDS)

        def up(_options):
            state = database_up()
            return [] if state is None else [Observation(int(state))]
        # Asked every minute. This also keeps a free Atlas cluster in use, which it pauses when idle.
        meter.create_observable_gauge("nl2mongo.database.up", callbacks=[up])
        meter.create_observable_gauge("nl2mongo.daily_limit.used", callbacks=[lambda _: [Observation(limit_used())]])
        meter.create_observable_gauge("nl2mongo.daily_limit.max", callbacks=[lambda _: [Observation(limit)]])

        logs = LoggerProvider(resource=resource, shutdown_on_exit=False)
        logs.add_log_record_processor(BatchLogRecordProcessor(OTLPLogExporter(endpoint=url + "/v1/logs", **send)))
        handler = _SendLogs(logs.get_logger("nl2mongo"))
        for name in LOGGERS:
            logging.getLogger(name).addHandler(handler)

        def stop_logs():
            for name in LOGGERS:
                logging.getLogger(name).removeHandler(handler)
            logs.shutdown()
        self._closers += [stop_logs, meters.shutdown]

    def count(self, outcome: str, model: str | None = None):
        if self._questions:
            self._questions.add(1, {"outcome": outcome, "model": model or "none"})

    def answered(self, request_id: str, question: str, ans):
        """After an answer: every step's time is already known, so the trace is written in one go."""
        outcome = outcome_of(ans)
        self.count(outcome, ans.model)
        if self._questions:
            for kind, n in ans.tokens.items():
                self._tokens.add(n or 0, {"kind": kind, "model": ans.model or "none"})
            for step, ms in ans.latency_ms.items():
                self._seconds.record(ms / 1000, {"step": step})
        if self._tracer:
            self._trace(request_id, question, outcome, ans)

    def failed(self, request_id: str, question: str, outcome: str):
        """No answer at all, such as when every model is out of quota."""
        self.count(outcome)
        if self._tracer:
            self._tracer.start_span("question", attributes={
                "langfuse.observation.input": question, "langfuse.observation.level": "ERROR",
                "langfuse.observation.status_message": outcome,
                "langfuse.observation.metadata.request_id": request_id}).end()

    def _trace(self, request_id, question, outcome, ans):
        from opentelemetry.trace import set_span_in_context  # noqa: PLC0415

        end = time.time_ns()
        start = end - int(ans.latency_ms["total"] * 1e6)
        root = self._tracer.start_span("question", start_time=start, attributes={
            "langfuse.observation.input": question, "langfuse.observation.output": ans.query,
            "langfuse.observation.level": "DEFAULT" if outcome == "answered" else "WARNING",
            "langfuse.observation.status_message": ans.rejected_reason or ans.error or "",
            "langfuse.observation.metadata.request_id": request_id,
            "langfuse.observation.metadata.outcome": outcome,
            "langfuse.observation.metadata.database": ans.database,
            "langfuse.observation.metadata.examples": json.dumps(ans.retrieved_ids),
            "langfuse.observation.metadata.row_count": str(ans.row_count)})
        inside = set_span_in_context(root)
        for step, kind in STEPS.items():
            if step not in ans.latency_ms:
                continue
            attributes = {"langfuse.observation.type": kind}
            if step == "generate":
                attributes |= {
                    "langfuse.observation.input": question, "langfuse.observation.output": ans.query,
                    "langfuse.observation.model.name": ans.model or "unknown",
                    "langfuse.observation.usage_details": json.dumps(
                        {"input": ans.tokens.get("prompt_tokens") or 0,
                         "output": ans.tokens.get("completion_tokens") or 0})}
            span = self._tracer.start_span(step, context=inside, start_time=start, attributes=attributes)
            start += int(ans.latency_ms[step] * 1e6)
            span.end(end_time=start)
        root.end(end_time=end)

    def close(self):
        """Sends what is still waiting."""
        for close in self._closers:
            close()
