# Product

## What it is

A capstone research project with a demo. It takes a question in plain English and writes a MongoDB query that answers it. The main output is a **fair comparison** of ways to do that, not a product people use every day.

It covers 1,517 question-and-answer pairs over 23 databases. 304 are held out for testing and 1,213 serve as examples (`README.md:104-110`).

## Who it is for

| Reader or user | What they need | Source |
|---|---|---|
| Capstone panel | See the approaches side by side, live, without it breaking | `apps/demo/README.md:3-5`, `:42-44` |
| Interviewers and employers | Evidence they can question and check | `docs/STUDY-GUIDE.md:1-6`, `docs/AZURE-PLAN.md:673-683` |
| The owner, and anyone re-running it | Know which number is current and how it was made | `CANONICAL_ARTIFACTS.md:1-10` |

**It has no real users.** The hosted version was a demo limited to one IP address, and it has been deleted (`docs/STUDY-GUIDE.md:227`, `docs/AZURE-PLAN.md:613-614`).

## What matters most, in order

The order is our reading of the docs. The owner has not confirmed it.

1. **Correct answers, judged by running the query.** Text similarity is only a side metric: two approaches 12.8 points apart in accuracy scored almost the same on it (`README.md:384`, `:401-405`).
2. **Fair comparisons.** Change one thing at a time. An early conclusion reversed once all approaches ran on the same software (`README.md:123-128`).
3. **Honest reporting.** Predictions are written down first, and misses are reported as misses (`docs/FINDING-azure-retrieval.md:25-26`, `:102-112`).
4. **Never harming the database.** Generated queries are meant to only read. A check enforces this, but it is not a guarantee (`docs/SECURITY.md`, risk 1).
5. **Cost and speed.** These are measured, but come last: about $0.005 and 1.7 seconds per question on the hosted version (`README.md:550-553`).

## Where it stands

All rows use the same 304 test questions.

| Approach | Correct | Source |
|---|---:|---|
| Small model, no help | 15 (4.9%) | `README.md:137` |
| Small model, fine-tuned | 103 (33.9%) | `README.md:139` |
| Small model with retrieved examples (RAG) | 142 (46.7%) | `README.md:138` |
| Same, database picked from the closest example | 149 (49.0%) | `docs/FINDING-rank1-vote.md:18-21` |
| gpt-4o with retrieved examples | 198 (65.1%) | `docs/FINDING-azure-generator.md:14-18` |
| **gpt-4o, database picked from the closest example** | **212 (69.7%)** | `docs/FINDING-azure-generator.md:85-95` |

Read these with care:

- gpt-4o results move by a few cases between runs (`docs/FINDING-azure-generator.md:46-62`).
- The scorer sometimes accepts a wrong query. A review of the first three approaches confirmed 2, 9 and 3 such cases (baseline, fine-tuned, RAG). These are minimums: 72 flagged rows are still marked unreviewed in `results/current/checks/false_positive_audit.csv`. The gpt-4o gains were not reviewed (`README.md:350-354`, `docs/FINDING-azure-generator.md:135-136`).
- gpt-4o may have seen the public Spider questions in training, so this says nothing about new databases (`docs/FINDING-azure-generator.md:141-142`).

## What we will not build

Each line follows from a recorded decision or limit.

- **Anything that writes to a database.** Read-only is the stated intent (`src/nl2mongo/evaluation/execute_queries.py:40-47`).
- **More work on ordering the retrieved examples.** It is already near its ceiling and did not improve answers (`docs/FINDING-reranking.md:297-298`).
- **A switch to hybrid search for accuracy.** The gain was not distinguishable from chance (`docs/FINDING-azure-retrieval.md:163-164`).
- **A weighted database vote.** In simulation, nothing beat "closest example" by more than one case, which is within noise (`docs/FINDING-rank1-vote.md:152-215`).
- **Scoring by text similarity.** See point 1 above.

## UNKNOWN

- Whether the owner wants a production service, multiple users, follow-up questions or support for other databases. No file rules these in or out.
- Any target for accuracy, cost or speed.
- What is planned next, and whether the capstone has been graded.
- Who else worked on this. Git history shows only the owner and Claude as authors.
