"""The public page: what a visitor sees, and what it sends to the service."""

import io
import json
import sys
import urllib.error

import pytest
from streamlit.testing.v1 import AppTest

from nl2mongo.paths import ROOT

DEMO = ROOT / "apps" / "demo"
ANSWER = {"database": "car_1", "query": "db.x.find({})", "safe": True, "error": None, "rows": [{"n": 1}],
          "row_count": 1, "truncated": False, "model": "groq:m", "cached": False}


@pytest.fixture
def page(monkeypatch):
    """Opens the page; `page(reply)` asks a question and returns the page and the requests sent."""
    monkeypatch.syspath_prepend(str(DEMO))
    monkeypatch.setenv("SERVICE_URL", "http://api:8000")
    monkeypatch.setenv("SERVICE_API_KEY", "k")

    def open_page(reply, question="How many cars?"):
        sent = []

        def urlopen(request, timeout):
            sent.append(request)
            if isinstance(reply, Exception):
                raise reply
            return io.BytesIO(json.dumps(reply).encode())
        monkeypatch.setattr("urllib.request.urlopen", urlopen)
        app = AppTest.from_file(str(DEMO / "public.py"), default_timeout=30).run()
        assert not app.exception and not sent, "opening the page must not use quota"
        app.text_input[0].set_value(question)
        app.button[0].click().run()
        assert not app.exception
        return app, sent
    yield open_page
    sys.modules.pop("curated_examples", None)


def http_error(code, detail):
    return urllib.error.HTTPError("u", code, "m", {}, io.BytesIO(json.dumps({"detail": detail}).encode()))


def test_a_question_is_answered(page):
    app, (request,) = page(ANSWER)
    assert request.full_url == "http://api:8000/query" and json.loads(request.data) == {"question": "How many cars?"}
    assert any(c.value == "db.x.find({})" for c in app.code) and json.loads(app.json[0].value) == [{"n": 1}]
    assert "Google may use it" in app.info[0].value


def test_an_empty_question_is_not_sent(page):
    app, sent = page(ANSWER, question="  ")
    assert not sent and app.warning


@pytest.mark.parametrize("reply, shown", [
    (http_error(429, "the daily limit for this demo is used up; try again tomorrow"), "daily limit"),
    (http_error(500, "secret-host"), "Something went wrong"),
    (urllib.error.URLError("secret-host refused"), "Something went wrong"),
])
def test_failures_are_explained_without_internals(page, reply, shown):
    app, _ = page(reply)
    assert shown in app.error[0].value and "secret-host" not in app.error[0].value


def test_an_unsafe_query_is_shown_as_not_run(page):
    app, _ = page(ANSWER | {"safe": False, "rows": None})
    assert "not run" in app.warning[0].value and not app.json


def test_the_visitor_address_is_passed_on(page, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr("streamlit.context", SimpleNamespace(headers={"cf-connecting-ip": "9.9.9.9"}))
    _, (request,) = page(ANSWER)
    assert request.get_header("X-visitor-ip") == "9.9.9.9"
