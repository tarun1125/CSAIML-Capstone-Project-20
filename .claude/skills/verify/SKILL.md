---
name: verify
description: Check this project end to end without private access or paid services, including that the published results still reproduce. Use before committing, before opening a pull request, after changing code, data, prompts, scoring or dependencies, or when asked whether something still works.
---

# Verify

```bash
.venv-verify/bin/python scripts/verify.py
```

If `.venv-verify` is missing, create it as in `CLAUDE.md`, "Set up". Run all checks before calling a change done. While working, name one to go faster: `scripts/verify.py scores`.

| Check | What a pass means |
|---|---|
| `tests` | The full test suite passes, nothing skipped, none removed |
| `frozen` | Published results, reference answers and test questions are unchanged and match their run records |
| `scores` | Cleaning and re-scoring the saved model output gives the published numbers, case by case |
| `audit` | The false-positive review still produces the published file |
| `retrieval` | Embedding, search, database choice, prompts and ranking metrics rebuild to the saved versions |
| `demo` | The demo opens, and its saved examples match the real results |
| `secrets` | No known key format in any file, or in any commit on this branch |

## When it fails

- Report the failure with its output. Fix the cause, not the check.
- **Never** skip or loosen a test, lower `MIN_TESTS`, change an expected number, widen `PLACEHOLDERS`, or run `--write-frozen-list` to get a pass. Each of those needs the owner's approval.
- If `secrets` finds a real key, tell the owner at once and do not repeat the value. Follow `docs/SECURITY.md`, "If a key leaks".
- New tests: raise `MIN_TESTS` to match.

## What a pass does not prove

Say so if a change touches one of these:

- **Queries still return the same rows from MongoDB.** Scores are recomputed from saved rows. Nothing runs against a database.
- **The models still write the same queries.** No model generates anything here: not Qwen, the fine-tuned adapter or gpt-4o.
- **The published 142 for RAG.** Its rows were overwritten (`CANONICAL_ARTIFACTS.md`), so only its table entry is checked. The re-scored run gives 143.
- **Older 61- and 305-question runs, CodeBLEU, BERTScore, the SQL cross-check, charts and reranker scores.** These are only checked for being unchanged.
- **The reference answers are right.** Only that they have not changed.
- **Azure, the container image, `infra/` scripts, and the demo's two live tabs.**
- **Every kind of secret.** Only known formats are found, and only in current files and this branch's commits.
- **A pull request that edits the checks themselves.** Review changes to `scripts/`, `.github/`, `tests/` and this file by hand.
