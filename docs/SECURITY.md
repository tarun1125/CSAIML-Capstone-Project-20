# Security

**The main danger:** a model writes code, and we run it with Python's `eval()` against a real database (`src/nl2mongo/evaluation/execute_queries.py:292-296`, `apps/service/pipeline.py:175`). Most controls exist because of this.

## What we protect

| Asset | Where it lives |
|---|---|
| The Atlas database and its login | `atlas-credentials.env`, described in code as holding the **admin** login (`src/nl2mongo/atlas_env.py:86-89`) |
| Azure and Hugging Face keys | `azure.env`, `atlas-credentials.env`; neither is in git (`.gitignore:1-5`) |
| The computer that runs `eval()` | The demo or benchmark machine, or the service container |
| Trust in the results | Frozen files listed in `CLAUDE.md` |
| Money | Azure usage; after leaving the free trial, nothing stops spending automatically (`docs/AZURE-PLAN.md:630-633`) |

The repo is **public** (`docs/AZURE-PLAN.md:121`). Anything committed is visible to everyone.

## Controls in place

**Every generated query,** in all three entry points, passes one check first (`src/nl2mongo/evaluation/execute_queries.py:251-289`). **It has had holes before (risk 1), so do not treat it as a guarantee.** It:

- allows only listed read methods and names (`:49-57`, `:251-259`)
- allows only the syntax that saved queries use, and only direct calls (`:200-235`)
- blocks write stages and server-side JavaScript inside a query at any depth (`:97-149`)
- blocks routes to other databases (`:187`) and arithmetic that could freeze the machine (`:193`)
- rejects what it cannot read, such as computed operator names (`:100-149`)

`tests/test_query_safety.py` covers these with 79 tests.

**The API service adds** (`apps/service/app.py`, `apps/service/pipeline.py`):

- an API key, and it will not start without one (`apps/service/app.py:119-121`, `:169`)
- a 500-character question limit, 10 requests a minute per caller, and 80 a day for all callers together (`apps/service/app.py:122-124`, `:171-187`)
- a list of 23 allowed databases; an empty list stops startup (`apps/service/pipeline.py:133-137`)
- `eval()` without Python's built-in functions (`apps/service/pipeline.py:175-178`)
- logs that hold a fingerprint of the question, not its text (`apps/service/app.py:177-201`). Good answers are kept in memory, with their questions, until the service restarts (`:86-107`)
- optional monitoring, off until its settings exist (`apps/service/monitoring.py`): Langfuse gets the question, the query, the model and timings; Grafana gets counts, speed and the log lines above. Neither gets database rows, visitor addresses or keys, and `tests/test_monitoring.py` checks the bytes that are sent

**The deployed version also had** a read-only database user, one allowed client IP, one fixed outgoing IP and keys held in Key Vault (`README.md:557-569`). These were settings in Azure and Atlas. They no longer exist (`docs/AZURE-PLAN.md:613-614`), so a new deployment must set them up again.

**Every pull request** runs the checks in `scripts/verify.py`, including a scan for known key formats. That job can only read the code, holds no keys and deploys nothing (`.github/workflows/verify.yml`). It cannot block a merge until the owner makes it required on GitHub.

**One workflow holds keys:** `.github/workflows/compare-models.yml` sends the practice questions to Groq or Gemini. A person with write access or its timer starts it, never a pull request. Each run gets only the one key it needs, and it deploys nothing.

## What could go wrong

| # | Risk | What limits it | Gap |
|---|---|---|---|
| 1 | **A generated query writes to or deletes data** | The check. Until 2026-12-25 it missed write methods that were not called directly; that is fixed and tested (`src/nl2mongo/evaluation/execute_queries.py:220-248`). A read-only database user, when deployed | **Local runs use the login described as admin**, so the check is the only barrier (`src/nl2mongo/atlas_env.py:86-94`). This was not the first hole found in it (`README.md:727-737`), so assume there may be more |
| 2 | Pipeline steps outside the approved list get through | Every step is checked, including pipelines inside `$facet`, `$lookup` and `$unionWith`; a pipeline that is not written out plainly is refused. Fixed and tested on 2026-12-26 (`src/nl2mongo/evaluation/execute_queries.py:150-190`) | Holes have been found here before, so assume there may be more |
| 3 | A huge result fills memory | In the service, 50 rows, and at most 10,000 loaded by one `list(...)` or `sorted(...)` inside a query (`apps/service/pipeline.py:52-66`, `:99-111`) | The limit counts rows, not bytes, and a list inside a list can return up to 10,000. Benchmark and demo have no limit |
| 4 | A slow query ties up the database | Time limits: 60 s locally, 15 s in the service (`src/nl2mongo/atlas_env.py:37`, `apps/service/pipeline.py:232`) | No limit on the database side (`src/nl2mongo/atlas_env.py:14-25`) |
| 5 | Someone else on the network uses the demo | Allowed-database list (`apps/demo/live_inference.py:338-346`); running queries is off by default in the live tab and the Azure tab (`apps/demo/app.py:236`) | The demo has no login and listens on every network interface by default (`apps/demo/live_inference.py:334-337`), so anyone who can reach it can tick the box |
| 6 | A caller avoids the rate limit | API key; a daily limit for all callers together; only the address header named in `CLIENT_IP_HEADER` is believed (`apps/service/app.py:110-114`) | The header is only safe when the service can be reached through the proxy alone. Counts start again on a restart, and the limiter is marked a placeholder (`:52-58`) |
| 7 | Error text reveals internals | The service returns a general message and logs only the error type (`apps/service/pipeline.py:184-189`) | The demo still shows the full error |
| 8 | Questions end up in logs | The service's log holds a fingerprint only. Langfuse, if switched on, holds the full question, and the public page says so | The demo logs up to 80 characters of each question (`apps/demo/live_inference.py:155`) |
| 9 | Data is wiped by a command | — | `atlas_verify_and_load.py --load --force` empties each collection before reloading it (`:61-67`) |
| 10 | Results are overwritten by accident | Git history, and a check that fails if a frozen file changes (`scripts/frozen.sha256`) | Several scripts write to committed files by default (`CLAUDE.md`) |
| 11 | A changed package breaks or attacks the setup | The service pins its versions (`apps/service/requirements.txt`). The checks also verify each package's hash (`requirements-verify.txt`) | `requirements.txt` mostly does not |
| 12 | A question reaches an outside company | Off by default; only with `GENERATOR=hosted`. The question, example questions with their queries, and collection and field names are sent, never database rows | Groq or Gemini gets each question. Google uses free-tier content to improve its products, so the page must say so before launch (`src/nl2mongo/rag/hosted_client.py`) |

## Risks we accept

Recorded in the repo:

- **A connection time limit instead of a per-query one.** Called "a deliberate tradeoff" (`src/nl2mongo/atlas_env.py:14-25`).
- **The deployed database user could read every database, not only the 23.** Narrowing it was called optional (`docs/AZURE-PLAN.md:419-420`).
- **A simple rate limiter until a better one is written** (`docs/AZURE-PLAN.md:423-424`).
- **The check is not a full sandbox** (`src/nl2mongo/evaluation/execute_queries.py:42-46`).

**Not decided:** risks 1, 2, 3, 5, 6, 7 and 8. No file shows the owner accepting them.

## Checked on 2026-12-25

- The current keys and passwords in `azure.env` and `atlas-credentials.env` do not appear anywhere in git history.
- Some Azure identifiers are public: an Application Insights connection string (`results/current/hosted_service/azure_smoke.manifest.json`), the service's old outgoing IP (`docs/AZURE-PLAN.md:413`) and resource names (`docs/AZURE-PLAN.md:3`). The plan says those resources were deleted, so the risk looks low.
- `main` has no branch protection on GitHub, so rule 2 in `CLAUDE.md` relies on people and agents following it.

## If a key leaks

Tell the owner at once and do not repeat the key. The owner should replace it at the provider first; removing it from git is not enough, because the repo is public. No incident plan exists in the repo.

## UNKNOWN

- What the current Atlas login can really do, and which IP addresses Atlas accepts.
- Whether Azure is still empty, and whether the final bill was checked (`docs/AZURE-PLAN.md:615`).
- Whether Atlas backups exist.
- Whether old keys were ever leaked. Only current values and common key patterns were searched.
- Whether Azure overwrites the address header in risk 6.
- The licence for this repo and for the Spider data in it. There is no LICENSE file.
