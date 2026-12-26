"""Ask one hosted model the practice questions, over several days if its free limit is small.

    python -m nl2mongo.rag.practice_hosted groq:openai/gpt-oss-120b --limit 5

Every answer is saved at once. Run it again to continue: answered questions are
skipped. It stops without an error when the model stays out of quota. Normally run by
.github/workflows/compare-models.yml, which holds the keys; score a finished file
with `python -m nl2mongo.rag.practice compare`.
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

from nl2mongo.paths import RESULTS
from nl2mongo.rag.hosted_client import (
    MAX_TOKENS, SEED, TEMPERATURE, HostedClient, ModelsUnavailable, parse_models, request_options,
)
from nl2mongo.rag.practice import PROMPTS_FILE

TRIES = 5
LONGEST_WAIT_S = 120  # a longer wait means the daily limit, not the per-minute one


def output_file(model: str) -> Path:
    return RESULTS / "new" / f"practice_{re.sub(r'[^a-z0-9.]+', '-', model.lower())}.json"


def in_fixed_order(prompts: list[dict]) -> list[dict]:
    """Shuffled once, so the first few questions already cover several databases."""
    prompts = sorted(prompts, key=lambda p: str(p["id"]))
    random.Random(SEED).shuffle(prompts)
    return prompts


def wait_time(error: ModelsUnavailable, attempt: int) -> float:
    """What the provider asks for, else 30 s more each time."""
    headers = getattr(getattr(error.__cause__, "response", None), "headers", {})
    try:
        return float(headers["retry-after"])
    except (KeyError, ValueError):
        return 30.0 * attempt


def ask(client, prompt: dict, sleep) -> dict | None:
    """The answer, or None when the model stays unavailable."""
    for attempt in range(1, TRIES + 1):
        try:
            return client.complete(prompt["system_prompt"], prompt["question"])
        except ModelsUnavailable as exc:
            wait = wait_time(exc, attempt)
            print(f"  {type(exc.__cause__).__name__}, asked to wait {wait:.0f} s", flush=True)
            if wait > LONGEST_WAIT_S or attempt == TRIES:
                return None
            sleep(wait + 1)


def answer_all(client, model: str, prompts: list[dict], output: Path, limit: int, sleep=time.sleep) -> list[dict]:
    """Add up to `limit` new answers to `output`."""
    answers = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    done = {str(a["id"]) for a in answers}
    if {a["model"] for a in answers} - {model} or done - {str(p["id"]) for p in prompts}:
        raise SystemExit(f"{output} is from another model or other questions")
    todo = [p for p in in_fixed_order(prompts) if str(p["id"]) not in done][:limit]
    for n, p in enumerate(todo, 1):
        reply = ask(client, p, sleep)
        if reply is None:
            print("Stopped: the model is out of quota or down. Run again later to continue.")
            break
        answers.append({"id": p["id"], "question": p["question"], "database": p["gold_database"],
                        "predicted_database": p["predicted_database"], "database_match": p["database_match"],
                        "complexity": p["complexity"]} | reply)
        # Replace in one step, so a stopped job cannot leave half a file.
        partial = output.with_suffix(".tmp")
        partial.write_text(json.dumps(answers, indent=2), encoding="utf-8")
        partial.replace(output)
        print(f"[{n}/{len(todo)}] {p['id']}: {reply['finish_reason']}, "
              f"{reply['prompt_tokens']}+{reply['completion_tokens']} tokens", flush=True)
    return answers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="provider:model, for example groq:openai/gpt-oss-120b")
    parser.add_argument("--limit", type=int, default=5, help="new questions to ask in this run")
    args = parser.parse_args()
    models = parse_models(args.model)
    if len(models) != 1:
        raise SystemExit("Give one model. A backup would mix two models in one score.")

    from nl2mongo.run_manifest import write_manifest
    prompts = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    output = output_file(models[0].name)
    answers = answer_all(HostedClient(models, os.environ), models[0].name, prompts, output, args.limit)
    if answers:
        write_manifest(output, script=__file__, arm="rag_hosted", model=models[0].name, adapter=None,
                       max_tokens=MAX_TOKENS, temp=TEMPERATURE, options=request_options(models[0]),
                       n_cases=len(answers), prompts_file="results/new/practice_prompts.json")
    print(f"{len(answers)}/{len(prompts)} answered -> {output.name}")
    if not answers:
        raise SystemExit("No answer at all: check the key, the model name and the quota.")


if __name__ == "__main__":
    main()
