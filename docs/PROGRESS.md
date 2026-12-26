# Deployment progress

**Now: running on Tarun's Mac first** (`scripts/run_local.py`). Oracle's free Arm servers in Hyderabad had no space on 2026-12-26, even at 1 CPU and 6 GB, so the server waits.

Goal: a public demo on an Oracle Cloud free VM, using Docker, Groq/Gemini, Langfuse, Grafana Cloud and a Cloudflare tunnel. No Kubernetes.

Tick a box only when its "Done when" is true. **You** = Tarun, **Claude** = done in a session. Last checked: 2026-12-26.

## Is it ready to deploy? Not yet

| Part | State | What was checked |
|---|---|---|
| Service without Azure | **Ready to package** | Started from only the files the container would hold, with FAISS search and Groq/Gemini settings, on this Mac. Model and database were fakes. Start 2.3 s, peak memory 546 MB |
| Groq/Gemini client | **Built, never called for real** | Tests use fake replies. Keys are saved in GitHub, accuracy unknown |
| Pull requests | **Merged** | PR 26 (practice questions) and PR 27 (Groq/Gemini client) |
| Containers, `compose.yaml` | **Written** | `.github/workflows/containers.yml` builds and starts them on an Arm machine for every change. Not yet run on the real server |
| Langfuse, Grafana | **Written, never sent to the real tools** | `apps/service/monitoring.py`. Tests read what is sent with a fake Langfuse and Grafana |
| Deploy workflow | **Missing** | Only the Groq and Gemini keys are saved in GitHub; the other secrets are still needed |
| VM, domain, read-only database login | **Not confirmed** | Only you can see these accounts |
| Safety for public use | **Service fixed** | Step 2 is done; the public demo page is still to come (step 3) |

## What I need from you

Never paste a key, password or login into a chat or a file in this repo. Put them in GitHub: repo Settings → Secrets and variables → Actions.

**Now (these block the next steps)**

- [x] Merge PR 26 and PR 27.
- [x] Save the Groq and Gemini keys in GitHub. Only `GROQ_API_KEY1` and `GEMINI_API_KEY` are used; `GROQ_API_KEY2` is not.
- [x] Merge the comparison workflow (PR 28).
- [ ] **Send the daily limits:** each account's free requests and tokens per day, from its dashboard. Those numbers are not secret.

**Before step 5 (go live)**

- [ ] **Oracle VM:** Ubuntu, Arm (A1), 2 CPUs and 12 GB, with a reserved public IP. Allow SSH with a key only. Open no web ports; the tunnel does not need them.
- [ ] **Atlas:** create a new login that can only read the 23 project databases, and add the VM's IP to the allowlist. Do not reuse the admin login.
- [ ] **Public link:** a domain on Cloudflare (a yearly fee), or Tailscale Funnel (free, `ts.net` address). Decide at launch; testing uses a free Cloudflare quick tunnel.
- [ ] **Accounts:** a Cloudflare tunnel, a Langfuse project and a Grafana Cloud stack, all on free plans.
- [ ] **GitHub secrets:** I will give you the exact list of names with step 5.

**Decisions**

- [ ] **Main model:** Groq or Gemini, after step 1 gives the scores. Gemini's free plan uses questions to improve Google's products, so the page must say so if it is used, even as the backup.
- [ ] **Fine-tuned model on the page:** yes or no, after step 3 measures its speed on the VM.

## Tasks

### 1. Choose the model (Claude)

The 240 practice questions are the validation set. The 304 test questions are only for the final check of the winner.

- [ ] Workflow that asks a hosted model the practice questions (`.github/workflows/compare-models.yml`). It stops at the daily quota and continues on the next run. Done when 5 questions work on each model.
- [ ] Run both models, score the answers on this Mac and compare. Done when both have a score out of 240 in `results/new/`. This is about 420,000 input tokens per model. At the limits Groq's page lists (100 requests and 200,000 tokens a day), Groq would take at least 3 days.
- [ ] Run only the winner on the 304 test questions, once. Done when it can be compared with gpt-4o's 212. Needs Atlas and your OK.

### 2. Make it safe for the public (Claude, can start now)

- [x] Believe only the proxy's address header in the rate limit (`CLIENT_IP_HEADER`), so a caller cannot fake theirs.
- [x] Add a total daily limit (`DAILY_LIMIT`, 80). Adjust it when the real free quota is known.
- [x] Hide raw database errors from callers.
- [x] Close the known gaps in the query check: nested pipeline steps, and nested `list(...)` that loads everything (`docs/SECURITY.md`, risks 2 and 3).
- [x] Send Decimal128 and NaN values as text. They used to cause a plain server error.
- Done when each has a test that fails without the fix.

### 3. Package it (Claude, first build on the VM)

- [ ] Build the service image on the VM's Arm processor. Done when `/healthz` answers there.
- [x] Public page (`apps/demo/public.py`) without the Mac-only tabs or the admin login, with a notice about what is sent.
- [x] `compose.yaml`: service, page, tunnel. No public ports, memory limits, automatic restart. Monitoring is added in step 4.
- [x] Reuse the answer when a question is repeated, so it costs no quota.
- [ ] Try the fine-tuned model in its own container. Done when seconds per answer are measured.

### 4. See what it is doing (Claude)

- [x] Send to Langfuse: question, generated query, model, tokens and timings. Never database rows.
- [x] Send to Grafana: counts by result, speed, tokens, daily limit used, database up or down, logs.
- [ ] Grafana dashboard and alerts for "down" and "quota nearly used up", once real numbers arrive. Logs keep only a fingerprint of the question.
- Done when one test question shows up in both.

### 5. Go live (both)

- [ ] Deploy workflow that you start by hand. It never runs on pull requests, because the repo is public.
- [ ] Change `apps/service/smoke.py` first: it needs Azure and would overwrite a published result.
- [ ] Deploy with the page behind a Cloudflare login, then run 50 questions into `results/new/`.
- [ ] Test a reboot, a redeploy and going back to the previous version.
- [ ] **You** open the page to everyone.

### 6. Tidy up (Claude)

- [ ] Update `README.md`, `DESIGN.md`, `SECURITY.md` and `CLAUDE.md`; rename the "RAG on Azure" tab; move the Azure scripts to `archive/`.

## Known risks

- **Free quota is small.** At 100 requests a day, a few visitors could use it up. The backup model and the daily limit soften this.
- **Oracle may take back an idle free VM.** The answer is a redeploy that is one click.
- **Free plans change.** Check the limits again just before going live.

## Log

- **2026-12-26:** Server put on hold; the page and API can run on the Mac with one command. Monitoring written; it replaces the Azure tracing.
- **2026-12-26:** Containers written. Groq's rules forbid using several accounts to get past a limit, so only one Groq key is used. On the first 105 practice questions Groq got 79 right and the small Qwen model 49.
- **2026-12-26:** Groq answered 5 of 5 practice questions; the full run is started. `gemini-3.8-flash` gave no answer in 10 tries, so two other Gemini models are added to the test. Safety fixes written.
- **2026-12-26:** readiness checked, this file created. PR 26 and PR 27 merged, keys saved in GitHub, comparison workflow written.
- **2026-12-25:** practice questions (PR 26) and Groq/Gemini client (PR 27) opened.
