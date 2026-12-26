# Security

**The main danger:** a model writes code, and we run it with Python's `eval()` against a real database (`src/nl2mongo/evaluation/execute_queries.py:279-283`, `apps/service/pipeline.py:141`). Most controls exist because of this.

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

**Every generated query,** in all three entry points, passes one check first (`src/nl2mongo/evaluation/execute_queries.py:238-276`). **It has had holes before (risk 1), so do not treat it as a guarantee.** It:

- allows only listed read methods and names (`:49-57`, `:251-259`)
- allows only the syntax that saved queries use, and only direct calls (`:200-235`)
- blocks write stages and server-side JavaScript inside a query at any depth (`:97-149`)
- blocks routes to other databases (`:187`) and arithmetic that could freeze the machine (`:193`)
- rejects what it cannot read, such as computed operator names (`:100-149`)

`tests/test_query_safety.py` covers these with 79 tests.

**The API service adds** (`apps/service/app.py`, `apps/service/pipeline.py`):

- an API key, and it will not start without one (`apps/service/app.py:93-95`, `:127`)
- a 500-character question limit, and 10 requests a minute per caller (`apps/service/app.py:96-97`, `:129-132`)
- a list of 23 allowed databases; an empty list stops startup (`apps/service/pipeline.py:99-103`)
- `eval()` without Python's built-in functions (`apps/service/pipeline.py:141-144`)
- logs that hold a fingerprint of the question, not its text (`apps/service/app.py:135-144`)

**The deployed version also had** a read-only database user, one allowed client IP, one fixed outgoing IP and keys held in Key Vault (`README.md:557-569`). These were settings in Azure and Atlas. They no longer exist (`docs/AZURE-PLAN.md:613-614`), so a new deployment must set them up again.

**Every pull request** runs the checks in `scripts/verify.py`, including a scan for known key formats. That job can only read the code, holds no keys and deploys nothing (`.github/workflows/verify.yml`). It cannot block a merge until the owner makes it required on GitHub.

**One workflow holds keys:** `.github/workflows/compare-models.yml` sends the practice questions to Groq or Gemini. Only a person with write access can start it, never a pull request. Each run gets only the one key it needs, and it deploys nothing.

## What could go wrong

| # | Risk | What limits it | Gap |
|---|---|---|---|
| 1 | **A generated query writes to or deletes data** | The check. Until 2026-12-25 it missed write methods that were not called directly; that is fixed and tested (`src/nl2mongo/evaluation/execute_queries.py:207-235`). A read-only database user, when deployed | **Local runs use the login described as admin**, so the check is the only barrier (`src/nl2mongo/atlas_env.py:86-94`). This was not the first hole found in it (`README.md:727-737`), so assume there may be more |
| 2 | Pipeline steps outside the approved list get through | Writes and JavaScript are still blocked at any depth | The step list is only checked on a plainly written, top-level pipeline. `$currentOp` nested in `$facet` passed on 2026-12-25 (`src/nl2mongo/evaluation/execute_queries.py:152-174`) |
| 3 | A huge result fills memory | 50-row limit in the service | A plain outer `list(...)` is removed first, but a nested one, such as inside `sorted()`, loads everything before the limit applies (`apps/service/pipeline.py:63-75`, `:131`). Benchmark and demo have no limit |
| 4 | A slow query ties up the database | Time limits: 60 s locally, 15 s in the service (`src/nl2mongo/atlas_env.py:37`, `apps/service/pipeline.py:193`) | No limit on the database side (`src/nl2mongo/atlas_env.py:14-25`) |
| 5 | Someone else on the network uses the demo | Allowed-database list (`apps/demo/live_inference.py:338-346`); running queries is off by default in the live tab and the Azure tab (`apps/demo/app.py:236`) | The demo has no login and listens on every network interface by default (`apps/demo/live_inference.py:334-337`), so anyone who can reach it can tick the box |
| 6 | A caller avoids the rate limit | API key; one allowed IP when deployed | The limiter trusts an address header that a caller may be able to set (`apps/service/app.py:85-88`), and is marked a placeholder (`:48-54`) |
| 7 | Error text reveals internals | Cut to 300 characters | Database errors go back to the caller (`apps/service/pipeline.py:148-149`) |
| 8 | Questions end up in logs | The service stores a fingerprint only | The demo logs up to 80 characters of each question (`apps/demo/live_inference.py:155`) |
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
