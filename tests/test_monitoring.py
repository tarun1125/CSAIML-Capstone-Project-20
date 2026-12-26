"""What monitoring sends, read from the real requests by a fake Langfuse and Grafana on this computer."""

import gzip
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceRequest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from nl2mongo.rag.hosted_client import ModelsUnavailable
from service.app import create_app
from service.monitoring import Monitoring
from service.pipeline import Answer

QUESTION = "How many secret-question-text singers?"
ROW = "secret-row-value"


class FakePipeline:
    mongo = None

    def answer(self, question, execute=True):
        if "busy" in question:
            raise ModelsUnavailable("x")
        if "broken" in question:
            raise ValueError("secret-host")
        return Answer(database="car_1", db_policy="rank1", retrieved_ids=[7, 8], query="db.cars.find({})", safe=True,
                      rows=[{"name": ROW}], row_count=1, model="groq:m",
                      tokens={"prompt_tokens": 2000, "completion_tokens": 30},
                      latency_ms={"embed": 5.0, "retrieve": 1.0, "generate": 900.0, "guard": 1.0, "execute": 90.0,
                                  "total": 1000.0})


@pytest.fixture
def receiver():
    got = []

    class Receive(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["content-length"]))
            if self.headers.get("content-encoding") == "gzip":
                body = gzip.decompress(body)
            got.append((self.path, self.headers, body))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), Receive)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", got
    server.shutdown()
    server.server_close()


def langfuse(url):
    return {"LANGFUSE_BASE_URL": url, "LANGFUSE_PROJECT_ID": "p1", "LANGFUSE_SECRET_KEY": "sk"}


def grafana(url):
    return {"GRAFANA_OTLP_ENDPOINT": url + "/otlp", "GRAFANA_INSTANCE_ID": "12", "GRAFANA_TOKEN": "t"}


def ask(env, *questions):
    app = create_app(pipeline=FakePipeline(), env={"SERVICE_API_KEY": "k", **env})
    logging.getLogger("service").setLevel(logging.INFO)
    with TestClient(app, raise_server_exceptions=False) as c:
        return [c.post("/query", json={"question": q}, headers={"x-api-key": "k"}).status_code for q in questions]


def spans(got):
    for path, headers, body in got:
        if path == "/api/public/otel/v1/traces":
            assert headers["authorization"] == "Bearer sk" and headers["langfuse-project-id"] == "p1"
            for r in ExportTraceServiceRequest.FromString(body).resource_spans:
                for s in r.scope_spans:
                    for span in s.spans:
                        yield span, {a.key.removeprefix("langfuse.observation."): a.value.string_value
                                     for a in span.attributes}


def points(got):
    out = {}
    for path, headers, body in got:
        if path == "/otlp/v1/metrics":
            assert headers["authorization"] == "Basic MTI6dA=="
            for r in ExportMetricsServiceRequest.FromString(body).resource_metrics:
                for s in r.scope_metrics:
                    for m in s.metrics:
                        for p in getattr(m, m.WhichOneof("data")).data_points:
                            labels = tuple(sorted((a.key, a.value.string_value) for a in p.attributes))
                            out[m.name, labels] = p.sum if m.HasField("histogram") else p.as_int
    return out


def test_langfuse_gets_the_question_the_query_and_the_timings(receiver):
    url, got = receiver
    assert ask(langfuse(url), QUESTION) == [200]
    sent = {span.name: (span, attributes) for span, attributes in spans(got)}
    assert set(sent) == {"question", "embed", "retrieve", "generate", "guard", "execute"}
    root, about = sent["question"]
    assert about["input"] == QUESTION and about["output"] == "db.cars.find({})" and about["metadata.outcome"] == "answered"
    assert root.end_time_unix_nano - root.start_time_unix_nano == 10**9
    step, about = sent["generate"]
    assert step.parent_span_id == root.span_id and step.trace_id == root.trace_id
    assert step.end_time_unix_nano - step.start_time_unix_nano == 9 * 10**8
    assert about["type"] == "generation" and about["model.name"] == "groq:m"
    assert json.loads(about["usage_details"]) == {"input": 2000, "output": 30}


def test_grafana_gets_counts_speed_and_the_daily_limit(receiver):
    url, got = receiver
    ask({**grafana(url), "DAILY_LIMIT": "3"}, "one", "one", "busy", "broken", "over")
    sent = points(got)
    outcomes = {dict(labels)["outcome"]: n for (name, labels), n in sent.items() if name == "nl2mongo.questions"}
    assert outcomes == {"answered": 1, "saved_answer": 1, "no_model": 1, "service_error": 1, "daily_limit": 1}
    assert sent["nl2mongo.duration", (("step", "total"),)] == 1.0
    assert sent["nl2mongo.tokens", (("kind", "prompt_tokens"), ("model", "groq:m"))] == 2000
    assert sent["nl2mongo.daily_limit.used", ()] == 3 and sent["nl2mongo.daily_limit.max", ()] == 3


def test_private_things_stay_out(receiver):
    url, got = receiver
    ask({**langfuse(url), **grafana(url)}, QUESTION, "broken")
    assert {path.rsplit("/", 1)[1] for path, _, _ in got} == {"traces", "metrics", "logs"}
    for path, _, body in got:
        assert ROW.encode() not in body and b"secret-host" not in body and b"testclient" not in body
        assert path.startswith("/api/public") or b"secret-question-text" not in body
    lines = [r.body.string_value for path, _, body in got if path.endswith("logs")
             for x in ExportLogsServiceRequest.FromString(body).resource_logs
             for s in x.scope_logs for r in s.log_records]
    assert any("db=car_1" in line for line in lines) and any("failed: ValueError" in line for line in lines)


@pytest.mark.parametrize("up, value", [(True, 1), (False, 0), (None, None)])
def test_grafana_knows_whether_the_database_is_up(receiver, up, value):
    url, got = receiver
    Monitoring(grafana(url), database_up=lambda: up).close()
    assert points(got).get(("nl2mongo.database.up", ())) == value


def test_answers_still_work_when_the_tools_are_down():
    nowhere = "http://127.0.0.1:9"
    monitoring = Monitoring({**langfuse(nowhere), **grafana(nowhere)})
    monitoring.answered("r", "q", FakePipeline().answer("q"))  # only queues; never raises


def test_off_by_default_and_half_filled_settings_are_refused():
    off = Monitoring({"LANGFUSE_BASE_URL": "", "GRAFANA_TOKEN": ""})
    off.answered("r", "q", FakePipeline().answer("q"))
    off.close()
    with pytest.raises(RuntimeError, match="LANGFUSE_SECRET_KEY"):
        Monitoring({"LANGFUSE_BASE_URL": "https://x", "LANGFUSE_PROJECT_ID": "p"})
