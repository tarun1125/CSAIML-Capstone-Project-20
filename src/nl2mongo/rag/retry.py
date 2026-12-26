"""Run the model's answer; if it visibly fails, ask again and keep the first answer that works.

    python -m nl2mongo.rag.retry --answers results/new/practice_first_answers.json \
        --output results/new/practice_retry_answers.json

"Visibly fails" means the query gives an error, no rows, or only zeros and blanks.
Queries run on the database the system PICKED, not the correct one, because the
correct one is not known when a real question is answered. If no new answer works,
the first answer is kept, so a question that worked the first time never changes.

This runs on the local database copies (offline_mongo), so it needs no Atlas.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

from nl2mongo.evaluation import offline_mongo
from nl2mongo.normalize import normalize
from nl2mongo.paths import RESULTS

TRIES = 5
TEMP = 0.7
SEED = 20261225


def is_blank(value) -> bool:
    """Nothing but zeros, nulls and empty text, at any depth."""
    if isinstance(value, dict):
        return all(is_blank(v) for v in value.values())
    if isinstance(value, list):
        return all(is_blank(v) for v in value)
    return value is None or value == 0 or value == ""


def outcome(query: str, database: str) -> str:
    """'works', 'fails', or 'unknown' when the local stand-in cannot run it."""
    with contextlib.redirect_stdout(io.StringIO()):
        state, rows = offline_mongo.run(normalize(query), database)
    if state == "unsupported":
        return "unknown"
    return "fails" if state == "error" or is_blank(rows) else "works"


def answer_again(first: str, database: str, ask, tries: int = TRIES) -> dict:
    """`ask(n)` returns the model's n-th new answer. Only a proven failure is retried."""
    seen = [outcome(first, database)]
    record = {"generated_query": first, "first_answer": first, "used_try": 0, "new_answers": [], "outcomes": seen}
    if seen[0] != "fails":
        return record
    for n in range(1, tries + 1):
        query = ask(n)
        record["new_answers"].append(query)
        seen.append(outcome(query, database))
        if seen[-1] == "works":
            record.update(generated_query=query, used_try=n)
            break
    return record


def mlx_asker():
    """The same small model and prompt as the first answer, with some randomness."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.sample_utils import make_sampler

    from nl2mongo.fine_tuning.generation_utils import generate_with_logprobs
    from nl2mongo.rag.generate_rag_mlx import MODEL

    model, tokenizer = load(MODEL)
    sampler = make_sampler(temp=TEMP)

    def ask(case, n):
        mx.random.seed(SEED + n)
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": case["system_prompt"]}, {"role": "user", "content": case["question"]}],
            add_generation_prompt=True)
        return generate_with_logprobs(model, tokenizer, prompt, max_tokens=300, sampler=sampler)[0]

    return ask, MODEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, default=RESULTS / "new" / "practice_prompts.json")
    parser.add_argument("--answers", type=Path, required=True, help="first answers, from generate_rag_mlx.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists. Choose a new name.")

    from nl2mongo.run_manifest import write_manifest
    prompts = {str(p["id"]): p for p in json.loads(args.prompts.read_text(encoding="utf-8"))}
    answers = json.loads(args.answers.read_text(encoding="utf-8"))
    if {str(a["id"]) for a in answers} != set(prompts):
        raise SystemExit("The answers and the prompts are not for the same questions. Is the first run finished?")

    ask, model = mlx_asker()
    out = []
    for i, a in enumerate(answers, 1):
        case = prompts[str(a["id"])]
        result = answer_again(a["generated_query"], case["predicted_database"], lambda n: ask(case, n))
        out.append({k: a[k] for k in ("id", "question", "database", "predicted_database")} | result)
        if result["outcomes"][0] == "fails":
            print(f"[{i}/{len(answers)}] {a['id']}: {result['outcomes']}", flush=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    write_manifest(args.output, script=__file__, arm="rag_retry", model=model, adapter=None, max_tokens=300,
                   temp=TEMP, tries=TRIES, seed=SEED, n_cases=len(out),
                   first_answers=str(args.answers), prompts_file=str(args.prompts))
    failed = [r for r in out if r["outcomes"][0] == "fails"]
    print(f"{len(failed)} first answers failed, {sum(r['used_try'] > 0 for r in failed)} replaced -> {args.output}")


if __name__ == "__main__":
    main()
