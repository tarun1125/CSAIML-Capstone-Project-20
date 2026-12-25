"""Practice questions: compare ideas here, never on the 304 test questions.

    python -m nl2mongo.rag.practice split     # choose them once -> results/new/practice_split.json
    python -m nl2mongo.rag.practice prompts   # baseline prompts -> results/new/practice_prompts.json
    python -m nl2mongo.rag.practice compare <before.json> <after.json>   # right answers in two runs

The questions come out of the 1,213 examples. Every practice question is removed
from the examples, so none is ever shown to the model as a hint.

All usable questions of data/training/23_databases/valid.jsonl are included. The
fine-tuned model never trained on those, so they are the only practice questions
that can judge it fairly; `finetuned_can_be_judged` marks them.
"""

import contextlib
import io
import json
import random
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

from nl2mongo.paths import QUESTIONS, RESULTS, RETRIEVAL, TRAINING

SIZE = 240
SEED = 20261225
TOP_K = 10
SPLIT_FILE = RESULTS / "new" / "practice_split.json"
PROMPTS_FILE = RESULTS / "new" / "practice_prompts.json"


def choose(pool: list[dict], finetune_valid: list[tuple[str, str]], size: int = SIZE) -> dict:
    """Pick `size` practice questions, spread over databases like the pool."""
    copies = Counter(c["question"].strip() for c in pool)
    # The test set shares no question text with the examples; keep that true here.
    usable = [c for c in pool if copies[c["question"].strip()] == 1]
    unseen = {q.strip() for q, _ in finetune_valid}
    chosen = [c for c in usable if c["question"].strip() in unseen]

    by_db = defaultdict(list)
    for c in usable:
        if c["question"].strip() not in unseen:
            by_db[c["database"]].append(c)
    rng = random.Random(SEED)
    for cases in by_db.values():
        rng.shuffle(cases)
    pool_size, have = Counter(c["database"] for c in pool), Counter(c["database"] for c in chosen)
    while len(chosen) < size:
        # Next question goes to the database furthest below its fair share.
        db = max(sorted(d for d in by_db if by_db[d]),
                 key=lambda d: size * pool_size[d] / len(pool) - have[d])
        chosen.append(by_db[db].pop())
        have[db] += 1
    return {
        "seed": SEED,
        "practice": [{"id": c["id"], "finetuned_can_be_judged": c["question"].strip() in unseen}
                     for c in chosen],
    }


def practice_ids() -> set[str]:
    return {str(p["id"]) for p in json.loads(SPLIT_FILE.read_text(encoding="utf-8"))["practice"]}


def allowed_rows(metadata: list[dict], held_out: set[str]) -> list[int]:
    """Rows of the example index that may be shown to the model."""
    return [i for i, m in enumerate(metadata) if str(m["id"]) not in held_out]


def write_split():
    if SPLIT_FILE.exists():
        raise SystemExit(f"{SPLIT_FILE} exists. Choosing again would change the practice set.")
    pool = json.loads((QUESTIONS / "rag_fewshot_pool.json").read_text(encoding="utf-8"))
    valid = []
    for line in (TRAINING / "23_databases" / "valid.jsonl").read_text(encoding="utf-8").splitlines():
        messages = json.loads(line)["messages"]
        valid.append((messages[1]["content"], messages[2]["content"]))
    split = choose(pool, valid)
    SPLIT_FILE.write_text(json.dumps(split, indent=2), encoding="utf-8")
    print(f"{len(split['practice'])} practice questions, "
          f"{sum(p['finetuned_can_be_judged'] for p in split['practice'])} unseen by the fine-tuned model")


def write_prompts():
    """The best small-model setup so far (10 examples, closest one picks the database)."""
    from nl2mongo.rag.build_prompts import build_system_prompt  # loads torch before faiss
    import faiss
    import numpy as np
    from nl2mongo.rag.schema_cards import build_cards

    metadata = json.loads((RETRIEVAL / "fewshot_metadata.json").read_text(encoding="utf-8"))
    pool = {str(c["id"]): c for c in json.loads((QUESTIONS / "rag_fewshot_pool.json").read_text(encoding="utf-8"))}
    index = faiss.read_index(str(RETRIEVAL / "fewshot.index"))
    vectors = index.reconstruct_n(0, index.ntotal)
    held_out = practice_ids()
    rows = np.array(allowed_rows(metadata, held_out))
    cards = defaultdict(list)
    for c in build_cards():
        cards[c["database"]].append(c)

    prompts = []
    for row, m in enumerate(metadata):
        if str(m["id"]) not in held_out:
            continue
        scores = vectors[rows] @ vectors[row]
        top = np.argsort(-scores, kind="stable")[:TOP_K]
        neighbors = [metadata[rows[i]] for i in top]
        assert not held_out & {str(n["id"]) for n in neighbors}, "practice question used as an example"
        database = neighbors[0]["database"]
        prompts.append({
            "id": m["id"], "question": m["question"],
            "gold_database": m["database"], "predicted_database": database,
            "database_match": database == m["database"],
            "retrieved_ids": [n["id"] for n in neighbors],
            "retrieved_neighbor_databases": [n["database"] for n in neighbors],
            "retrieved_scores": [float(scores[i]) for i in top],
            "complexity": pool[str(m["id"])].get("complexity"),
            "system_prompt": build_system_prompt(neighbors, database, cards),
        })
    PROMPTS_FILE.write_text(json.dumps(prompts, indent=2), encoding="utf-8")
    print(f"{len(prompts)} prompts, right database {sum(p['database_match'] for p in prompts)} -> {PROMPTS_FILE}")


def chance(gained: int, lost: int) -> float:
    """How often luck alone gives a split at least this uneven (exact McNemar test)."""
    n = gained + lost
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n)


def compare(before_file: str, after_file: str):
    """Score two runs on the local database copies, question by question."""
    from nl2mongo.evaluation.offline_mongo import judge
    from nl2mongo.normalize import normalize
    cases = {str(c["id"]): c for c in json.loads((QUESTIONS / "rag_fewshot_pool.json").read_text(encoding="utf-8"))}
    verdicts = []
    for name in (before_file, after_file):
        answers = {str(r["id"]): r["generated_query"] for r in json.loads(Path(name).read_text(encoding="utf-8"))}
        if set(answers) != practice_ids():
            raise SystemExit(f"{name} does not answer exactly the practice questions")
        run = {}
        for i in sorted(answers, key=lambda i: cases[i]["database"]):
            with contextlib.redirect_stdout(io.StringIO()):
                query = normalize(answers[i])
            run[i] = judge(query, cases[i]["database"], cases[i]["normalized_query"])[0]
        right = sum(v == "right" for v in run.values())
        print(f"{name}: {right}/{len(run)} = {right / len(run):.1%} {dict(Counter(run.values()))}")
        verdicts.append(run)
    before, after = verdicts
    gained = [i for i in before if before[i] != "right" and after[i] == "right"]
    lost = [i for i in before if before[i] == "right" and after[i] != "right"]
    print(f"gained {len(gained)} {gained}\nlost {len(lost)} {lost}\np = {chance(len(gained), len(lost)):.4f}")


if __name__ == "__main__":
    {"split": write_split, "prompts": write_prompts, "compare": compare}[sys.argv[1]](*sys.argv[2:])
