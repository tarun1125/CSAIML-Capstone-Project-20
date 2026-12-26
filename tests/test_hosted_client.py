"""The Groq/Gemini client: what it sends, when it uses the backup, and what it refuses to hide."""

from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from nl2mongo.rag.hosted_client import HostedClient, HostedModel, ModelsUnavailable, parse_models, request_options
from service.app import create_app
from service.pipeline import build_generator

KEYS = {"GROQ_API_KEY": "g", "GEMINI_API_KEY": "m"}
BOTH = parse_models("groq:openai/gpt-oss-120b, gemini:gemini-3.8-flash")


def status_error(kind, code):
    response = httpx.Response(code, request=httpx.Request("POST", "https://example.test"))
    return kind("x", response=response, body=None)


def client(replies, models=BOTH):
    """`replies` maps provider -> text to return, or an error to raise. Also returns what was sent."""
    sent, made = [], []

    def make_client(base_url, **settings):
        provider = "groq" if "groq" in base_url else "gemini"
        made.append((provider, settings))

        def create(**request):
            sent.append((provider, request))
            reply = replies[provider]
            if isinstance(reply, Exception):
                raise reply
            message = SimpleNamespace(content=reply)
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                                   usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2))
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    return HostedClient(models, KEYS, make_client), sent, made


def test_main_model_answers_and_is_named():
    c, sent, made = client({"groq": "```python\ndb.x.find({})\n```", "gemini": "unused"})
    out = c.complete("SYSTEM", "QUESTION")
    assert out["generated_query"] == "db.x.find({})" and out["model"] == "groq:openai/gpt-oss-120b"
    assert sent == [("groq", {
        "model": "openai/gpt-oss-120b",
        "messages": [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "QUESTION"}],
        "temperature": 0.0, "max_completion_tokens": 1024, "seed": 42, "reasoning_effort": "low"})]
    assert {p: s["api_key"] for p, s in made} == {"groq": "g", "gemini": "m"}
    assert all(s["max_retries"] == 0 for _, s in made)


@pytest.mark.parametrize("failure", [
    status_error(openai.RateLimitError, 429),
    status_error(openai.InternalServerError, 503),
    openai.APITimeoutError(request=httpx.Request("POST", "https://example.test")),
])
def test_backup_answers_when_the_main_model_is_unavailable(failure):
    c, sent, _ = client({"groq": failure, "gemini": "db.x.find({})"})
    assert c.complete("s", "q")["model"] == "gemini:gemini-3.8-flash"
    assert [p for p, _ in sent] == ["groq", "gemini"]


def test_a_bad_key_is_not_hidden_by_the_backup():
    c, sent, _ = client({"groq": status_error(openai.AuthenticationError, 401), "gemini": "db.x.find({})"})
    with pytest.raises(openai.AuthenticationError):
        c.complete("s", "q")
    assert [p for p, _ in sent] == ["groq"]


def test_all_models_unavailable_is_a_503_not_a_crash():
    busy = status_error(openai.RateLimitError, 429)
    c, _, _ = client({"groq": busy, "gemini": busy})
    with pytest.raises(ModelsUnavailable):
        c.complete("s", "q")
    pipeline = SimpleNamespace(answer=lambda question, execute: c.complete("s", question))
    app = create_app(pipeline=pipeline, env={"SERVICE_API_KEY": "k"})
    with TestClient(app) as http:
        r = http.post("/query", json={"question": "q"}, headers={"x-api-key": "k"})
    assert r.status_code == 503 and "try again later" in r.json()["detail"]


def test_an_empty_answer_stays_empty():
    c, _, _ = client({"groq": None})
    assert c.complete("s", "q")["generated_query"] == ""


@pytest.mark.parametrize("name, options", [
    ("groq:qwen/qwen3.8-27b", {"seed": 42, "reasoning_effort": "none"}),
    ("groq:llama-3.3-70b-versatile", {"seed": 42}),
    ("gemini:gemini-3.8-flash", {"reasoning_effort": "low"}),
])
def test_each_model_gets_only_settings_it_accepts(name, options):
    assert request_options(HostedModel(*name.split(":", 1))) == options


@pytest.mark.parametrize("text", ["", "gemini-3.8-flash", "openai:gpt-4o", "groq:"])
def test_bad_model_settings_stop_the_start(text):
    with pytest.raises(ValueError, match="HOSTED_MODELS"):
        parse_models(text)


def test_generator_setting():
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        build_generator({"GENERATOR": "hosted", "HOSTED_MODELS": "gemini:gemini-3.8-flash"})
    with pytest.raises(ValueError, match="GENERATOR"):
        build_generator({"GENERATOR": "nope"})
    assert callable(build_generator({"GENERATOR": "hosted", "HOSTED_MODELS": "groq:a", "GROQ_API_KEY": "g"}))
