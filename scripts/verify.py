"""Check this project end to end without private access or paid services.

    python scripts/verify.py              # everything
    python scripts/verify.py scores       # one or more checks by name
    python scripts/verify.py --list

Needs only requirements-verify.txt. No database, API key or GPU. The first run
downloads one public model (about 90 MB). After that every check runs with the
network blocked, in its own process, and all checks run at the same time.

Exit code 0 means every check passed. What this cannot check is listed in
.claude/skills/verify/SKILL.md.
"""

import argparse
import contextlib
import csv
import functools
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN_LIST = ROOT / "scripts" / "frozen.sha256"

# "Frozen files" in CLAUDE.md.
# Two README files and an empty placeholder are not results.
FROZEN_PATHS = ["data", "results", ":!data/README.md", ":!results/README.md", ":!results/new/.gitkeep"]

# The exact model files the prompts were built with, not "whatever is newest".
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDER_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
                  "special_tokens_map.json", "model.safetensors"]

# Deleting tests must not make the run greener. Raise this when tests are added.
MIN_TESTS = 266

# Every full-size (304 question) run whose rows were saved:
#   raw model output, cleaned queries, scored rows, published number correct
RUNS = {
    "baseline": ("results/current/baseline/qwen_baseline_mlx_testslice_results.json",
                 "results/current/baseline/qwen_baseline_mlx_testslice_normalized.json",
                 "results/current/baseline/qwen_baseline_testslice_execution_results_mlx.json", 15),
    "fine-tuned": ("results/current/finetuned_1000_steps/finetuned_full304_23db_1000iter_results.json",
                   "results/current/finetuned_1000_steps/finetuned_full304_23db_1000iter_normalized.json",
                   "results/current/finetuned_1000_steps/finetuned_full304_23db_1000iter_execution_results.json", 103),
    "fine-tuned, 200 steps": ("results/old/finetuned_200_steps/finetuned_full304_23db_results.json",
                              "results/old/finetuned_200_steps/finetuned_full304_23db_normalized.json",
                              "results/old/finetuned_200_steps/finetuned_full304_23db_execution_results.json", 73),
    "RAG, no foreign keys": ("results/comparisons/rag_no_foreign_keys/qwen_rag_mlx_nofk_results.json",
                             "results/comparisons/rag_no_foreign_keys/qwen_rag_mlx_nofk_normalized.json",
                             "results/comparisons/rag_no_foreign_keys/qwen_rag_execution_results_mlx.json", 141),
    "RAG, re-scored": ("results/current/rag_vote/qwen_rag_mlx_fk_results.json",
                       "results/current/rag_vote/qwen_rag_mlx_fk_normalized.json",
                       "results/current/rag_vote/qwen_rag_fk_k10_execution_results.json", 143),
    "RAG, closest example": ("results/current/rag_closest/qwen_rag_mlx_rank1_k10_results.json",
                             "results/current/rag_closest/qwen_rag_rank1_k10_normalized.json",
                             "results/current/rag_closest/qwen_rag_rank1_k10_execution_results.json", 149),
    "RAG, hybrid search": ("results/comparisons/rag_hybrid_search/qwen_rag_mlx_azhyb_k10_results.json",
                           "results/comparisons/rag_hybrid_search/qwen_rag_azhyb_k10_normalized.json",
                           "results/comparisons/rag_hybrid_search/qwen_rag_azhyb_k10_execution_results.json", 148),
    "RAG, hybrid + closest": ("results/comparisons/rag_hybrid_closest/qwen_rag_mlx_rank1_azhyb_k10_results.json",
                              "results/comparisons/rag_hybrid_closest/qwen_rag_rank1_azhyb_k10_normalized.json",
                              "results/comparisons/rag_hybrid_closest/qwen_rag_rank1_azhyb_k10_execution_results.json", 150),
    "RAG, reranked K=10": ("results/comparisons/rag_reranked_10/qwen_rag_mlx_rerankQ_k10_results.json",
                           "results/comparisons/rag_reranked_10/qwen_rag_rerankQ_k10_normalized.json",
                           "results/comparisons/rag_reranked_10/qwen_rag_rerankQ_k10_execution_results.json", 141),
    "RAG, K=5": ("results/comparisons/rag_5_examples/qwen_rag_mlx_k5_results.json",
                 "results/comparisons/rag_5_examples/qwen_rag_k5_normalized.json",
                 "results/comparisons/rag_5_examples/qwen_rag_k5_execution_results.json", 141),
    "RAG, reranked K=5": ("results/comparisons/rag_reranked_5/qwen_rag_mlx_rerankQ_k5_results.json",
                          "results/comparisons/rag_reranked_5/qwen_rag_rerankQ_k5_normalized.json",
                          "results/comparisons/rag_reranked_5/qwen_rag_rerankQ_k5_execution_results.json", 129),
    "RAG, reranked with query K=5": ("results/comparisons/rag_reranked_with_query_5/qwen_rag_mlx_rerankQQ_k5_results.json",
                                     "results/comparisons/rag_reranked_with_query_5/qwen_rag_rerankQQ_k5_normalized.json",
                                     "results/comparisons/rag_reranked_with_query_5/qwen_rag_rerankQQ_k5_execution_results.json", 131),
    "fine-tuned, 6 databases": ("results/comparisons/finetuned_6_databases/finetuned_full304_results.json",
                                "results/comparisons/finetuned_6_databases/finetuned_full304_normalized.json",
                                "results/comparisons/finetuned_6_databases/finetuned_full304_execution_results.json", 48),
    "gpt-4o": ("results/current/gpt4o_vote/aoai_gpt4o_k10_results.json",
               "results/current/gpt4o_vote/qwen_rag_aoai_gpt4o_k10_normalized.json",
               "results/current/gpt4o_vote/qwen_rag_aoai_gpt4o_k10_execution_results.json", 198),
    "gpt-4o, closest example": ("results/current/gpt4o_closest/aoai_gpt4o_rank1_k10_results.json",
                                "results/current/gpt4o_closest/qwen_rag_aoai_gpt4o_rank1_k10_normalized.json",
                                "results/current/gpt4o_closest/qwen_rag_aoai_gpt4o_rank1_k10_execution_results.json", 212),
}

# The published score tables. 142 has no saved rows (CANONICAL_ARTIFACTS.md, "The
# RAG case-level caveat"), so it can be read but not recomputed.
SCORE_TABLES = [
    ("results/current/rag_vote/rag_vs_baseline_scores_mlx.csv", "Qwen-Baseline(test-slice)", 15),
    ("results/current/rag_vote/rag_vs_baseline_scores_mlx.csv", "Qwen-RAG", 142),
    ("results/comparisons/rag_no_foreign_keys/rag_vs_baseline_scores_mlx_nofk.csv", "Qwen-RAG", 141),
    ("results/current/finetuned_1000_steps/finetuned_23db_scores_1000iter.csv", "Fine-tuned(23db-trained-full304)", 103),
]

# The same numbers where people read them.
STATED = [
    ("README.md", "| Zero-shot baseline | 4.9% (15/304) |"),
    ("README.md", "| RAG (K=10, FK-included, canonical) | 46.7% (142/304) |"),
    ("README.md", "**33.9% (103/304)**"),
    ("README.md", "**149/304 (49.0%)**"),
    ("docs/FINDING-azure-generator.md", "**198/304 (65.1%)**"),
    ("docs/FINDING-azure-generator.md", "212/304 (69.7%)"),
]

# Commit 50d08b8 removed the live service address from this file after its
# manifest was written, so the recorded hash can no longer match.
EDITED_AFTER_MANIFEST = {"results/current/hosted_service/azure_smoke.manifest.json"}


class Failed(Exception):
    pass


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def fail_if(problems, what):
    if problems:
        shown = "\n".join(f"  - {p}" for p in problems[:10])
        more = f"\n  ... and {len(problems) - 10} more" if len(problems) > 10 else ""
        raise Failed(f"{what}:\n{shown}{more}")


def block_network():
    """Any attempt to leave this machine is an error, not a slow surprise."""
    import socket

    real_connect = socket.socket.connect

    def connect(self, address):
        if self.family != getattr(socket, "AF_UNIX", None) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise OSError(f"verify.py blocks the network; something tried to reach {address[0]}")
        return real_connect(self, address)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect


# --------------------------------------------------------------------- checks

def check_tests():
    """The whole test suite, with nothing skipped."""
    import pytest

    class Count:
        outcomes = Counter()

        def pytest_runtest_logreport(self, report):
            if report.when == "call" or report.outcome != "passed":
                self.outcomes["xfail" if hasattr(report, "wasxfail") else report.outcome] += 1

    count = Count()
    code = pytest.main(["tests", "-q", "-p", "no:cacheprovider"], plugins=[count])
    seen = dict(count.outcomes)
    if code != 0:
        raise Failed(f"pytest exit code {int(code)}: {seen}")
    if set(seen) != {"passed"}:
        raise Failed(f"tests were skipped or marked as expected failures: {seen}")
    if seen["passed"] < MIN_TESTS:
        raise Failed(f"only {seen['passed']} tests ran; expected at least {MIN_TESTS}. Were tests removed?")
    return f"{seen['passed']} tests passed, none skipped"


def check_frozen():
    """Published results, reference answers and test questions are unchanged."""
    from nl2mongo.paths import current_path
    expected = dict(reversed(line.split("  ", 1)) for line in FROZEN_LIST.read_text().splitlines())
    problems = []
    for path, digest in expected.items():
        if not (ROOT / path).exists():
            problems.append(f"missing: {path}")
        elif sha256(ROOT / path) != digest:
            problems.append(f"changed: {path}")
    unlisted = set(git("ls-files", *FROZEN_PATHS).splitlines()) - set(expected)
    problems += [f"new file, not in scripts/frozen.sha256: {p}" for p in sorted(unlisted)]
    fail_if(problems, "frozen files differ (changing them needs the owner's approval)")

    manifests, hashed = git("ls-files", "*.manifest.json").splitlines(), 0
    for path in manifests:
        record = load(path)
        # Run records keep the path they were written with; follow the file to its place today.
        made = current_path(record["results_file"])
        if path in EDITED_AFTER_MANIFEST:
            continue
        if sha256(ROOT / made) != record["results_sha256"]:
            problems.append(f"{path} does not match {made}")
        hashed += 1
    fail_if(problems, "results differ from the record made when they were produced")
    return f"{len(expected)} files unchanged, {hashed} run records match"


def check_scores():
    """Rebuild every published score from saved model output and saved rows."""
    from nl2mongo.evaluation.execute_queries import check_query_is_safe, results_match

    gold = {str(r["id"]): r["result"] for r in load("data/questions/gold_results.json")}
    test_ids = {str(c["id"]) for c in load("data/questions/rag_test.json")}
    pool_ids = {str(c["id"]) for c in load("data/questions/rag_fewshot_pool.json")}
    problems = []
    if (len(test_ids), len(pool_ids), len(test_ids & pool_ids)) != (304, 1213, 0):
        problems.append(f"split is {len(test_ids)} test / {len(pool_ids)} examples / "
                        f"{len(test_ids & pool_ids)} shared; expected 304 / 1213 / 0")
    problems += [f"reference answer {r['id']} is rejected by the safety check"
                 for r in load("data/questions/reference_queries.json")
                 if not check_query_is_safe(r["normalized_query"])[0]]

    with tempfile.TemporaryDirectory() as tmp:
        jobs = {}
        for name, (raw, cleaned, _, _) in RUNS.items():
            out = Path(tmp) / f"{len(jobs)}.json"
            jobs[name] = (out, cleaned, subprocess.Popen(
                [sys.executable, "-m", "nl2mongo.normalize", raw, str(out)], cwd=ROOT,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True))
        for name, (out, cleaned, job) in jobs.items():
            _, err = job.communicate()
            if job.returncode:
                problems.append(f"{name}: normalize.py failed: {err.strip()[-300:]}")
            elif json.loads(out.read_text()) != load(cleaned):
                problems.append(f"{name}: cleaning the saved output no longer gives {cleaned}")

    lines = []
    for name, (_, cleaned, scored, published) in RUNS.items():
        rows = load(scored)
        queries = {str(r["id"]): r["normalized_query"] for r in load(cleaned)}
        if {str(r["id"]) for r in rows} != test_ids or len(rows) != 304:
            problems.append(f"{name}: does not cover exactly the 304 test questions")
        correct, wrong_verdict, wrong_query = 0, [], []
        with contextlib.redirect_stdout(io.StringIO()):  # results_match reports loose matches
            for r in rows:
                ok = r["status"] == "PASS" and results_match(r["result"], gold[str(r["id"])])
                correct += ok
                if ok != (r["execution_accuracy"] is True):
                    wrong_verdict.append(r["id"])
                if r["query"] != queries.get(str(r["id"])):
                    wrong_query.append(r["id"])
        if wrong_verdict:
            problems.append(f"{name}: scoring now disagrees with the saved verdict on "
                            f"{len(wrong_verdict)} cases, e.g. {wrong_verdict[:3]}")
        if wrong_query:
            problems.append(f"{name}: {len(wrong_query)} scored queries differ from {cleaned}")
        if correct != published:
            problems.append(f"{name}: recomputed {correct}/304, published {published}/304")
        lines.append(f"{name} = {correct}")

    for path, arm, published in SCORE_TABLES:
        with (ROOT / path).open(encoding="utf-8") as f:
            found = {row["Arm"]: row["Correct"] for row in csv.DictReader(f)}.get(arm)
        if found != str(published):
            problems.append(f"{path}: {arm} says {found}, expected {published}")
    for path, text in STATED:
        if text not in (ROOT / path).read_text(encoding="utf-8"):
            problems.append(f"{path} no longer states: {text}")
    fail_if(problems, "published results could not be reproduced")
    return f"{len(RUNS)} runs x 304 questions recomputed: " + "; ".join(lines)


def check_audit():
    """The false-positive audit still produces the committed file."""
    published = ROOT / "results/current/checks/false_positive_audit.csv"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "audit.csv"
        run = subprocess.run([sys.executable, "-m", "nl2mongo.evaluation.audit_false_positives", "--csv", str(out)],
                             cwd=ROOT, capture_output=True, text=True)
        if run.returncode:
            raise Failed(f"audit script failed: {run.stderr.strip()[-500:]}")
        if out.read_bytes() != published.read_bytes():
            raise Failed(f"the audit no longer reproduces {published.relative_to(ROOT)}")
        rows = list(csv.DictReader(out.open(encoding="utf-8")))
    verdicts = Counter(r["verdict"] for r in rows)
    return f"{len(rows)} rows identical ({verdicts['CONFIRMED_FP']} confirmed wrong)"


def differences(new, old, where=""):
    """Exact, except that numbers may move by 0.00001 (processors round differently)
    and a saved path may be the old place of a file that has moved."""
    from nl2mongo.paths import current_path
    if isinstance(old, dict) and isinstance(new, dict):
        if set(old) != set(new):
            return [f"{where}: fields differ {sorted(set(old) ^ set(new))[:3]}"]
        return [d for k in old for d in differences(new[k], old[k], f"{where}/{k}")]
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [f"{where}: length {len(new)}, saved {len(old)}"]
        return [d for i, (n, o) in enumerate(zip(new, old)) for d in differences(n, o, f"{where}/{i}")]
    if isinstance(old, float) and isinstance(new, (int, float)):
        return [] if new == old or abs(new - old) <= 1e-5 else [f"{where}: {new}, saved {old}"]
    if new == old or (isinstance(old, str) and new == current_path(old)):
        return []
    new, old = str(new), str(old)
    at = max(len(os.path.commonprefix([new, old])) - 20, 0)  # show where they part, not how they start
    return [f"{where}: {new[at:at + 80]!r}, saved {old[at:at + 80]!r}"]


def check_retrieval():
    """Embed, search, pick the database and build all prompts again."""
    if "VERIFY_EMBEDDER" not in os.environ:
        raise Failed(f"could not download {EMBEDDER}: {os.environ['VERIFY_NO_EMBEDDER']}")
    # These scripts write into the repo they belong to, so they run in a temporary copy.
    jobs = {
        "results/current/rag_vote/rag_prompts.json": ["nl2mongo.rag.build_prompts", "10"],
        "results/current/rag_closest/rag_prompts_rank1_k10.json": ["nl2mongo.rag.build_prompts", "--db-policy", "rank1", "10"],
        "results/comparisons/retrieval/retrieval_eval.json": ["nl2mongo.rag.eval_retrieval", "--with-execution"],
    }
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "repo"
        for path in git("ls-files", "src", "data", "results").splitlines():
            if (ROOT / path).exists():
                (copy / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / path, copy / path)
        for path in jobs:
            (copy / path).write_text("")  # emptied, so a script that writes nothing cannot pass
        env = os.environ | {"OMP_NUM_THREADS": "2", "PYTHONPATH": str(copy / "src")}
        running = {path: subprocess.Popen([sys.executable, str(ROOT / "scripts/verify.py"), "--run-script", *cmd],
                                          cwd=copy, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                   for path, cmd in jobs.items()}
        problems = []
        for path, job in running.items():
            output, _ = job.communicate()
            if job.returncode:
                problems.append(f"{' '.join(jobs[path])} failed: {output.strip()[-600:]}")
                continue
            problems += [f"{path}{d}" for d in differences(json.loads((copy / path).read_text()), load(path))]
    fail_if(problems, "rebuilt retrieval output differs from the saved files")
    matches = [sum(p["database_match"] for p in load(path)) for path in list(jobs)[:2]]
    return f"608 prompts and the ranking metrics rebuilt; right database {matches[0]} (vote), {matches[1]} (closest)"


def check_demo():
    """The demo opens and shows the saved examples, and they are the real ones."""
    from streamlit.testing.v1 import AppTest

    sys.path.insert(0, str(ROOT / "apps" / "demo"))
    from curated_examples import CURATED_EXAMPLES

    app = AppTest.from_file(str(ROOT / "apps" / "demo" / "app.py"), default_timeout=60).run()
    fail_if([e.value for e in app.exception], "the demo crashed")
    problems = []
    for key in ("select_baseline", "select_rag", "select_finetuned", "select_compare"):
        for example in CURATED_EXAMPLES:
            app.selectbox(key=key).set_value(example["id"]).run()
            problems += [f"{key} {example['id']}: {e.value}" for e in app.exception]
    fail_if(problems, "a saved example crashed the demo")

    for arm, run in (("baseline", "baseline"), ("rag", "RAG, no foreign keys"), ("finetuned", "fine-tuned")):
        saved = {str(r["id"]): r for r in load(RUNS[run][2])}
        for example in CURATED_EXAMPLES:
            real, shown = saved[str(example["id"])], example[arm]
            for field in ("query", "status", "execution_accuracy"):
                if shown[field] != real[field]:
                    problems.append(f"{example['id']} {arm} {field}: demo shows {str(shown[field])[:60]!r}, "
                                    f"saved result is {str(real[field])[:60]!r}")
    fail_if(problems, "the demo does not match the saved results")
    return f"{len(CURATED_EXAMPLES)} examples open in 4 tabs and match the saved results"


# Known formats only. "Random-looking text" detectors are left out: this repo is
# full of hashes and query text, and noise teaches people to ignore the check.
SECRET_DETECTORS = [
    "ArtifactoryDetector", "AWSKeyDetector", "AzureStorageKeyDetector", "BasicAuthDetector",
    "DiscordBotTokenDetector", "GitHubTokenDetector", "GitLabTokenDetector", "JwtTokenDetector",
    "MailchimpDetector", "NpmDetector", "OpenAIDetector", "PrivateKeyDetector", "PypiTokenDetector",
    "SendGridDetector", "SlackDetector", "SquareOAuthDetector", "StripeDetector",
    "TelegramBotTokenDetector", "TwilioKeyDetector",
]
# Formats this project uses that the library does not know.
PROJECT_SECRETS = {
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "Groq key": re.compile(r"\bgsk_[A-Za-z0-9]{30,}"),
    "Google API key": re.compile(r"\bAIza[A-Za-z0-9_-]{35}"),
    "Azure OpenAI key": re.compile(r"\b[A-Za-z0-9]{32,}(?:AAAB|AAAA|ACYe|ACHY)[A-Za-z0-9]{10,}\b"),
    "Azure Search key": re.compile(r"\b[A-Za-z0-9]{42}AzSe[A-Za-z0-9]{6}\b"),
    "value given to a password, key or token setting": re.compile(
        r"""(?i)(?:password|passwd|secret|api_?key|admin_?key|access_?key|token|account_?key)["']?\s*[:=]\s*"""
        r"""["']?(?=[^\s"']*\d)(?=[^\s"']*[A-Za-z])([A-Za-z0-9+/_\-.~!@#%^&*]{20,})"""),
}
# Example logins in comments, such as user:pass@host. Whole value only.
PLACEHOLDERS = {"pass", "password", "***"}
PRIVATE_FILES = re.compile(r"(^|/)(\.env(\..+)?|[^/]*\.env|atlas-ro-uri\.txt|id_rsa|id_ed25519|[^/]*\.(pem|p12|pfx|key))$")


def find_secrets(lines, detectors):
    """(place, kind) for each hit. The value itself is never returned or printed."""
    for place, line in lines:
        for kind, pattern in PROJECT_SECRETS.items():
            if pattern.search(line):
                yield place, kind
        for detector in detectors:
            if any(value not in PLACEHOLDERS for value in detector.analyze_string(line)):
                yield place, detector.secret_type


def check_secrets():
    """No keys or passwords in the files, or in any commit this branch adds."""
    from detect_secrets.core.plugins.util import get_mapping_from_secret_type_to_class
    detectors = [cls() for cls in get_mapping_from_secret_type_to_class().values()
                 if cls.__name__ in SECRET_DETECTORS]
    if len(detectors) != len(SECRET_DETECTORS):
        raise Failed("some secret detectors are missing; was detect-secrets upgraded?")

    # A made-up token must be caught, or a clean result means nothing.
    canary = "ghp_" + "a1B2" * 9
    if not list(find_secrets([("self-test", canary)], detectors)):
        raise Failed("the scanner missed its own test token")

    def file_lines():
        # New files count too, so a problem shows before it is committed.
        for path in git("ls-files", "--cached", "--others", "--exclude-standard", "-z").split("\0"):
            full = ROOT / path
            if not path or not full.is_file():
                continue
            data = full.read_bytes()
            if b"\0" in data[:8000]:
                continue
            for number, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
                yield f"{path}:{number}", line

    base = os.environ.get("VERIFY_BASE", "origin/main")
    try:
        commits = git("rev-list", f"{base}..HEAD").split()
    except subprocess.CalledProcessError:
        raise Failed(f"cannot compare with {base}; run: git fetch origin main") from None

    def commit_lines():
        # A key that was added and then removed is still public in the history.
        for commit in commits:
            for line in git("show", "--format=%B", "--unified=0", "--no-ext-diff", commit).splitlines():
                yield f"commit {commit[:7]}", line

    private = [p for p in git("ls-files").splitlines() if PRIVATE_FILES.search(p)]
    private += [f"{p} (in this branch's history)" for c in commits
                for p in git("show", "--format=", "--name-only", c).splitlines() if PRIVATE_FILES.search(p)]
    seen, count = set(), 0

    def counted(lines):
        nonlocal count
        for place, line in lines:
            # The same text always gives the same answer, and results repeat a lot.
            if line not in seen:
                seen.add(line)
                count += 1
                yield place, line

    problems = [f"private file committed: {p}" for p in private]
    problems += [f"{place}: looks like a {kind}"
                 for lines in (file_lines(), commit_lines()) for place, kind in find_secrets(counted(lines), detectors)]
    fail_if(problems, "possible secrets (values hidden). If real, replace the key at its provider first")
    return f"{count} different lines clean, {len(commits)} branch commits included"


CHECKS = {name[6:]: fn for name, fn in list(globals().items()) if name.startswith("check_")}


# --------------------------------------------------------------------- runner

def fetch_embedder():
    """Local folder holding the pinned model. The only step that may download."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"  # plain HTTPS also works behind a proxy
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    from huggingface_hub import snapshot_download
    want = dict(repo_id=EMBEDDER, revision=EMBEDDER_REVISION, allow_patterns=EMBEDDER_FILES, token=False)
    try:
        folder = snapshot_download(**want, local_files_only=True)
        if (Path(folder) / "model.safetensors").exists():
            return folder
    except Exception:  # noqa: BLE001 -- not cached yet, so download it
        pass
    return snapshot_download(**want)


def run_script(argv):
    """Run one of the repo's scripts, unchanged, with the pinned model."""
    import runpy
    block_network()
    from nl2mongo.rag import embed_utils
    if not Path(embed_utils.__file__).resolve().is_relative_to(Path.cwd().resolve()):
        raise SystemExit(f"would run code outside the temporary copy: {embed_utils.__file__}")
    for loader in (embed_utils.AutoTokenizer, embed_utils.AutoModel):
        pinned = functools.partial(loader.from_pretrained, os.environ["VERIFY_EMBEDDER"])
        loader.from_pretrained = lambda name, pinned=pinned: pinned()
    sys.argv = argv
    runpy.run_module(argv[0], run_name="__main__", alter_sys=True)


def run_child(name):
    block_network()
    started = time.perf_counter()
    try:
        message, ok = CHECKS[name](), True
    except Failed as e:
        message, ok = str(e), False
    Path(os.environ["VERIFY_REPORT"]).write_text(
        json.dumps({"ok": ok, "message": message, "seconds": time.perf_counter() - started}))
    return 0 if ok else 1


def write_frozen_list():
    paths = git("ls-files", *FROZEN_PATHS).splitlines()
    FROZEN_LIST.write_text("".join(f"{sha256(ROOT / p)}  {p}\n" for p in paths))
    print(f"wrote {len(paths)} hashes to {FROZEN_LIST.relative_to(ROOT)}")


def main():
    if sys.argv[1:2] == ["--run-script"]:
        return run_script(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checks", nargs="*", metavar="check", help=", ".join(CHECKS))
    parser.add_argument("--list", action="store_true", help="show what each check does")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--write-frozen-list", action="store_true",
                        help="record new hashes for the frozen files; only with the owner's approval")
    args = parser.parse_args()
    if args.child:
        return run_child(args.child)
    if args.write_frozen_list:
        return write_frozen_list()
    if args.list:
        for name, fn in CHECKS.items():
            print(f"{name:<10} {fn.__doc__}")
        return 0
    unknown = set(args.checks) - set(CHECKS)
    if unknown:
        parser.error(f"unknown check: {', '.join(sorted(unknown))}")

    started = time.perf_counter()
    names = args.checks or list(CHECKS)
    before = git("status", "--porcelain")
    # Keys on this machine must not reach the checks, or a pass here might not
    # be a pass anywhere else.
    env = {k: v for k, v in os.environ.items()
           if not re.search(r"(?i)azure|mongo|atlas|api_?key|token|secret|password", k)}
    env |= {"PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUTF8": "1", "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}
    if "retrieval" in names:
        try:
            env["VERIFY_EMBEDDER"] = str(fetch_embedder())
        except Exception as e:  # noqa: BLE001 -- reported as a failed check; the rest still run
            env["VERIFY_NO_EMBEDDER"] = f"{type(e).__name__}: {str(e)[:300]}"

    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        running = {}
        for name in names:
            report, log = Path(tmp) / f"{name}.json", Path(tmp) / f"{name}.log"
            with log.open("w") as out:
                running[name] = (report, log, subprocess.Popen(
                    [sys.executable, __file__, "--child", name], cwd=ROOT,
                    env=env | {"VERIFY_REPORT": str(report)}, stdout=out, stderr=subprocess.STDOUT))
        for name, (report, log, process) in running.items():
            code = process.wait()
            output = log.read_text(errors="replace")
            if report.exists():
                result = json.loads(report.read_text())
            else:  # crashed before it could report
                result = {"ok": False, "message": f"crashed (exit code {code})", "seconds": 0.0}
            result["ok"] = result["ok"] and code == 0
            results[name] = result
            print(f"{'PASS' if result['ok'] else 'FAIL'}  {name:<10} {result['seconds']:5.1f}s  {result['message']}")
            if not result["ok"]:
                print("  --- last output ---\n  " + "\n  ".join(output.strip().splitlines()[-25:]))

    changed = git("status", "--porcelain") != before
    if changed:
        print("FAIL  the checks changed files in the repo; see: git status")
    bad = [n for n, r in results.items() if not r["ok"]]
    ok = not bad and not changed
    print(f"\n{'PASSED' if ok else 'FAILED'}: {len(results) - len(bad)} of {len(results)} checks, "
          f"{time.perf_counter() - started:.0f} seconds")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
