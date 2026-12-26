# Tests for the served pipeline (service/) and the shared Azure OpenAI call
# (src/nl2mongo/rag/aoai_client.py). No network, no model, no Atlas: every external piece
# is a fake.
#
# The one that matters most is test_served_prompt_is_the_benchmark_prompt: fed
# the exemplars recorded in results/current/rag_closest/rag_prompts_rank1_k10.json, the service
# must build a byte-identical system prompt. That is the "import, don't copy"
# rule of docs/AZURE-PLAN.md, checked rather than asserted.
#
#   python -m pytest tests/ -q

import json
import logging
from types import SimpleNamespace

import pytest


from fastapi.testclient import TestClient  # noqa: E402

from service.app import FixedWindowLimiter, RecentAnswers, create_app  # noqa: E402
from service.pipeline import RagPipeline, take_rows  # noqa: E402
from nl2mongo.paths import RETRIEVAL, result_file  # noqa: E402

METADATA = json.loads((RETRIEVAL / "fewshot_metadata.json").read_text(encoding="utf-8"))
ROW_OF_ID = {m["id"]: i for i, m in enumerate(METADATA)}


def cards_by_db():
    from nl2mongo.rag.schema_cards import build_cards
    out = {}
    for c in build_cards():
        out.setdefault(c["database"], []).append(c)
    return out


CARDS = cards_by_db()
CARD_DB = METADATA[0]["database"]


class FakeRetriever:
    name = "fake"

    def __init__(self, rows):
        self.rows = rows

    def search(self, question, qvec, k):
        return [(r, 1.0) for r in self.rows[:k]]


class FakeCursor:
    def __init__(self, docs):
        self.docs, self.pulled = docs, 0

    def __iter__(self):
        for d in self.docs:
            self.pulled += 1
            yield d

    def sort(self, *a, **k):
        return self

    def limit(self, n):
        return FakeCursor(self.docs[:n])


class FakeDB:
    def __init__(self, docs):
        self.docs, self.cursors = docs, []

    def __getattr__(self, name):
        db = self

        class Coll:
            def find(self, *a, **k):
                c = FakeCursor(db.docs)
                db.cursors.append(c)
                return c

            def count_documents(self, *a, **k):
                return len(db.docs)
        return Coll()

    __getitem__ = __getattr__


class FakeMongo(dict):
    def __missing__(self, name):
        self[name] = FakeDB([{"n": i} for i in range(200)])
        return self[name]


def make_pipeline(rows, query, db_policy="rank1", mongo=None, capture=None):
    def generate(system_prompt, question):
        if capture is not None:
            capture.append(system_prompt)
        return {"generated_query": query, "model": "fake", "prompt_tokens": 1, "completion_tokens": 1}
    return RagPipeline(embed=lambda texts: None, retriever=FakeRetriever(rows), metadata=METADATA,
                       cards_by_db=CARDS, generate=generate,
                       mongo_client=mongo if mongo is not None else FakeMongo(),
                       db_policy=db_policy)


# --- the benchmark contract -------------------------------------------------

def test_served_prompt_is_the_benchmark_prompt():
    cases = json.loads((result_file("rag_prompts_rank1_k10.json")).read_text(encoding="utf-8"))[:40]
    for case in cases:
        captured = []
        p = make_pipeline([ROW_OF_ID[i] for i in case["retrieved_ids"]], "db.x.count_documents({})",
                          capture=captured)
        ans = p.answer(case["question"], execute=False)
        assert ans.database == case["predicted_database"], case["id"]
        assert captured[0] == case["system_prompt"], f"prompt drift on {case['id']}"


def test_vote_policy_matches_the_vote_prompts_file():
    case = json.loads((result_file("rag_prompts.json")).read_text(encoding="utf-8"))[0]
    p = make_pipeline([ROW_OF_ID[i] for i in case["retrieved_ids"]], "db.x.count_documents({})",
                      db_policy="vote")
    assert p.answer(case["question"], execute=False).database == case["predicted_database"]


# --- safety -----------------------------------------------------------------

def test_empty_allowlist_refuses_to_start():
    with pytest.raises(RuntimeError, match="allowlist"):
        RagPipeline(embed=None, retriever=None, metadata=[], cards_by_db={}, generate=None,
                    mongo_client=None)


@pytest.mark.parametrize("query", [
    'db.client["other"].x.find({})',          # back-reference to another database
    '"a" * 10**12',                             # pure-Python blowup
    '__import__("os").system("id")',
    'db.x.aggregate([{"$out": "pwned"}])',
    "",                                         # empty generation
])
def test_unsafe_generation_is_never_executed(query):
    mongo = FakeMongo()
    ans = make_pipeline([0], query, mongo=mongo).answer("q")
    assert not ans.safe and ans.rejected_reason
    assert ans.rows is None and not mongo, "nothing may touch the database"


def test_rows_are_capped_without_draining_the_cursor():
    mongo = FakeMongo()
    ans = make_pipeline([0], "db.singer.find({})", mongo=mongo).answer("q")
    assert ans.safe and ans.row_count == 50 and ans.truncated
    (db,) = mongo.values()
    assert db.cursors[0].pulled == 51, "reads max_rows + 1 to detect truncation, no more"


def test_execution_errors_are_data_not_500s():
    ans = make_pipeline([0], "db.x.find({}).nonexistent_but_allowed()", mongo=FakeMongo()).answer("q")
    assert not ans.safe  # rejected by the method allowlist first
    ans = make_pipeline([0], "db.x.find({}).sort({'a': 1}).limit(3)", mongo=FakeMongo()).answer("q")
    assert ans.safe and ans.row_count == 3 and ans.error is None


def test_database_error_text_stays_private(caplog):
    class Broken(dict):
        def __missing__(self, name):
            raise RuntimeError("cluster0.secret-host.mongodb.net refused user admin")
    with caplog.at_level(logging.INFO, logger="service"):
        ans = make_pipeline([0], "db.x.find({})", mongo=Broken()).answer("q")
    assert ans.error == "the database could not run this query"
    assert "RuntimeError" in caplog.text and "secret-host" not in caplog.text


@pytest.mark.parametrize("query", ["sorted(list(db.x.find({})))", "len(list(db.x.find({})))", "[list(db.x.find({}))]"])
def test_a_nested_list_cannot_load_everything(query, monkeypatch):
    monkeypatch.setattr("service.pipeline.MAX_LOADED", 100)
    mongo = FakeMongo()  # 200 rows
    ans = make_pipeline([0], query, mongo=mongo).answer("q")
    assert ans.safe and ans.rows is None and "more than 100 rows" in ans.error
    (db,) = mongo.values()
    assert db.cursors[0].pulled == 101


def test_nested_list_still_works_on_small_results():
    assert make_pipeline([0], "len(list(db.x.find({})))").answer("q").rows == 200


def test_values_json_cannot_hold_are_sent_as_text():
    from bson import Decimal128
    db = FakeDB([{"price": Decimal128("1.50"), "avg": float("nan"), "n": 2}])
    mongo = FakeMongo({CARD_DB: db})
    app = create_app(pipeline=make_pipeline([0], "db.x.find({})", mongo=mongo), env={"SERVICE_API_KEY": "k"})
    with TestClient(app) as c:
        r = c.post("/query", json={"question": "q"}, headers={"x-api-key": "k"})
    assert r.status_code == 200 and r.json()["rows"] == [{"price": "1.50", "avg": "nan", "n": 2}]


def test_take_rows_shapes():
    assert take_rows(None, 5) == ([], False)
    assert take_rows({"a": 1}, 5) == ([{"a": 1}], False)
    assert take_rows(7, 5) == (7, False)
    assert take_rows(iter(range(10)), 3) == ([0, 1, 2], True)


def test_latency_is_reported_per_stage():
    ans = make_pipeline([0], "db.x.count_documents({})").answer("q")
    assert set(ans.latency_ms) >= {"embed", "retrieve", "generate", "guard", "execute", "total"}
    assert ans.rows == 200


# --- HTTP layer -------------------------------------------------------------

@pytest.fixture
def client():
    app = create_app(pipeline=make_pipeline([0], "db.x.count_documents({})"),
                     env={"SERVICE_API_KEY": "test-key", "RATE_LIMIT_PER_MIN": "3"})
    with TestClient(app) as c:
        yield c


def test_refuses_to_start_without_an_api_key():
    with pytest.raises(RuntimeError, match="SERVICE_API_KEY"):
        create_app(pipeline=object(), env={})


def test_healthz_needs_no_key(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["n_databases"] == 23


@pytest.mark.parametrize("headers", [{}, {"x-api-key": "wrong"}])
def test_query_requires_the_key(client, headers):
    assert client.post("/query", json={"question": "q"}, headers=headers).status_code == 401


def test_long_questions_rejected(client):
    r = client.post("/query", json={"question": "x" * 501}, headers={"x-api-key": "test-key"})
    assert r.status_code == 400


def test_rate_limit(client):
    h = {"x-api-key": "test-key"}
    codes = [client.post("/query", json={"question": "q"}, headers=h).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def codes_for(env, headers):
    app = create_app(pipeline=make_pipeline([0], "db.x.count_documents({})"), env={"SERVICE_API_KEY": "k", **env})
    with TestClient(app) as c:
        return [c.post("/query", json={"question": f"q{i}"}, headers={"x-api-key": "k", **h}).status_code
                for i, h in enumerate(headers)]


def answers_for(query, questions, **env):
    """What the service returns, and how often the model was asked."""
    asked = []
    app = create_app(pipeline=make_pipeline([0], query, capture=asked), env={"SERVICE_API_KEY": "k", **env})
    with TestClient(app) as c:
        return [c.post("/query", json=q, headers={"x-api-key": "k"}) for q in questions], len(asked)


def test_a_repeated_question_costs_no_quota():
    replies, asked = answers_for("db.x.find({})", [{"question": "How many?"}, {"question": " How  many? "}],
                                 DAILY_LIMIT="1")
    first, second = (r.json() for r in replies)
    assert asked == 1 and (first["cached"], second["cached"]) == (False, True)
    assert second["rows"] == first["rows"] and second["request_id"] != first["request_id"]


def test_only_the_same_question_and_good_answers_are_reused():
    questions = [{"question": "who is Ann"}, {"question": "who is ann"}, {"question": "who is Ann", "execute": False}]
    assert answers_for("db.x.find({})", questions)[1] == 3
    assert answers_for("db.x.drop()", [{"question": "q"}] * 2)[1] == 2


def test_repeats_still_count_for_the_visitor_limit():
    replies, _ = answers_for("db.x.find({})", [{"question": "q"}] * 3, RATE_LIMIT_PER_MIN="2")
    assert [r.status_code for r in replies] == [200, 200, 429]


def test_recent_answers_stay_few():
    recent = RecentAnswers(size=2)
    for q in "abc":
        recent.keep(q, True, {"safe": True, "error": None})
    assert recent.get("a", True) is None and recent.get("c", True)


def test_a_made_up_address_does_not_avoid_the_rate_limit():
    fake = [{"x-forwarded-for": f"1.1.1.{i}", "cf-connecting-ip": f"1.1.1.{i}"} for i in range(3)]
    assert codes_for({"RATE_LIMIT_PER_MIN": "2"}, fake) == [200, 200, 429]
    fake = [{"x-forwarded-for": f"1.1.1.{i}", "cf-connecting-ip": "2.2.2.2"} for i in range(3)]
    assert codes_for({"RATE_LIMIT_PER_MIN": "2", "CLIENT_IP_HEADER": "cf-connecting-ip"}, fake) == [200, 200, 429]


def test_callers_behind_the_proxy_are_counted_apart():
    people = [{"cf-connecting-ip": f"1.1.1.{i}"} for i in range(3)]
    assert codes_for({"RATE_LIMIT_PER_MIN": "1", "CLIENT_IP_HEADER": "cf-connecting-ip"}, people) == [200] * 3


def test_daily_limit_covers_all_callers_together():
    people = [{"cf-connecting-ip": f"1.1.1.{i}"} for i in range(4)]
    assert codes_for({"DAILY_LIMIT": "3", "CLIENT_IP_HEADER": "cf-connecting-ip"}, people) == [200, 200, 200, 429]


def test_response_shape_and_logs_never_hold_the_question(client, caplog):
    secret = "How many singers are there in the secret-question-text?"
    with caplog.at_level(logging.INFO, logger="service"):
        r = client.post("/query", json={"question": secret}, headers={"x-api-key": "test-key"})
    body = r.json()
    assert r.status_code == 200 and body["safe"] and body["database"] and body["question_sha256"]
    assert "secret-question-text" not in caplog.text


def test_limiter_window_resets():
    t = [0.0]
    lim = FixedWindowLimiter(2, clock=lambda: t[0])
    assert [lim.allow("a"), lim.allow("a"), lim.allow("a")] == [True, True, False]
    assert lim.allow("b")
    t[0] = 60.0
    assert lim.allow("a")


# --- the shared Azure OpenAI call ---------------------------------------------

def test_complete_sends_exactly_the_g1_request():
    from nl2mongo.rag.aoai_client import complete
    sent = {}

    class FakeCompletions:
        def create(self, **kw):
            sent.update(kw)
            msg = SimpleNamespace(content="```python\ndb.x.find({})\n```<|im_end|>junk")
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                                   model="m", system_fingerprint="fp",
                                   usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2))

    fake = SimpleNamespace(settings={"deployment": "gpt-4o"},
                           client=lambda: SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())))
    out = complete(fake, "SYSTEM", "QUESTION")
    assert sent == {"model": "gpt-4o",
                    "messages": [{"role": "system", "content": "SYSTEM"},
                                 {"role": "user", "content": "QUESTION"}],
                    "temperature": 0.0, "max_tokens": 300, "seed": 42}
    assert out["generated_query"] == "db.x.find({})"  # clean(): fences and stop marker removed
