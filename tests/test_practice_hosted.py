"""The hosted practice run: it continues where it stopped, and stops at the daily limit."""

import json

import httpx
import openai
import pytest

from nl2mongo.rag.hosted_client import ModelsUnavailable
from nl2mongo.rag.practice import PROMPTS_FILE
from nl2mongo.rag.practice_hosted import TRIES, answer_all, in_fixed_order, output_file
from test_hosted_client import client, parse_models

MODEL = "groq:openai/gpt-oss-120b"
PROMPTS = [{"id": f"q{i}", "question": f"question {i}", "system_prompt": "s", "gold_database": "a",
            "predicted_database": "b", "database_match": False, "complexity": "easy"} for i in range(6)]


def busy(**headers):
    response = httpx.Response(429, headers=headers, request=httpx.Request("POST", "https://example.test"))
    return openai.RateLimitError("x", response=response, body=None)


def hosted(reply):
    replies = {"groq": reply}
    return client(replies, parse_models(MODEL))[:2] + (replies,)


def test_second_run_asks_only_what_is_left(tmp_path):
    out = tmp_path / "a.json"
    c, sent, _ = hosted("db.x.find({})")
    assert len(answer_all(c, MODEL, PROMPTS, out, limit=2)) == 2
    answer_all(c, MODEL, PROMPTS, out, limit=100)
    saved = json.loads(out.read_text())
    assert len(sent) == 6 and {a["id"] for a in saved} == {p["id"] for p in PROMPTS}
    assert saved[0]["database"] == "a" and saved[0]["generated_query"] == "db.x.find({})"


def test_a_short_limit_is_waited_out(tmp_path):
    c, sent, replies = hosted(busy(**{"retry-after": "7"}))
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        replies["groq"] = "db.x.find({})"

    assert len(answer_all(c, MODEL, PROMPTS, tmp_path / "a.json", limit=1, sleep=sleep)) == 1
    assert waits == [8] and len(sent) == 2


@pytest.mark.parametrize("error, requests", [(busy(**{"retry-after": "3600"}), 1), (busy(), TRIES)])
def test_the_daily_limit_stops_the_run_and_keeps_the_answers(tmp_path, error, requests):
    out = tmp_path / "a.json"
    c, sent, replies = hosted("db.x.find({})")
    answer_all(c, MODEL, PROMPTS, out, limit=2)
    replies["groq"] = error
    before = len(sent)
    assert len(answer_all(c, MODEL, PROMPTS, out, limit=100, sleep=lambda s: None)) == 2
    assert len(sent) - before == requests and len(json.loads(out.read_text())) == 2


def test_another_models_file_is_refused(tmp_path):
    out = tmp_path / "a.json"
    c, _, _ = hosted("db.x.find({})")
    answer_all(c, MODEL, PROMPTS, out, limit=1)
    with pytest.raises(SystemExit, match="another model"):
        answer_all(c, "gemini:gemini-3.8-flash", PROMPTS, out, limit=1)


def test_reason_is_kept_for_the_wait():
    c, _, _ = hosted(busy())
    with pytest.raises(ModelsUnavailable) as e:
        c.complete("s", "q")
    assert isinstance(e.value.__cause__, openai.RateLimitError)


def test_first_questions_are_mixed_and_names_are_safe():
    prompts = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    order = in_fixed_order(prompts)
    assert order == in_fixed_order(prompts[::-1]) and len({p["gold_database"] for p in order[:5]}) >= 4
    assert output_file(MODEL).name == "practice_groq-openai-gpt-oss-120b.json"
    assert output_file("gemini:gemini-3.8-flash").name == "practice_gemini-gemini-3.8-flash.json"
