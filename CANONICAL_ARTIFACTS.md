# Canonical artifacts

Which file to read for each published number, and which same-named siblings are
superseded.

Every result sits in a folder that says its status: `results/current/`,
`results/comparisons/` or `results/old/`. [`results/README.md`](results/README.md)
describes every folder. This file goes one level deeper, to single files.

**Nothing in this file is a claim about what the numbers mean** — see the README
for that, and `results/current/checks/false_positive_audit.csv` for how many of the "correct"
cases survive review.

---

## The three canonical arms (304-case held-out test set, unified MLX-LM stack)

| Arm | Published | Generation | Normalized | Case-level execution results | Aggregate |
| --- | ---: | --- | --- | --- | --- |
| Zero-shot baseline | 15/304 (4.9%) | `results/current/baseline/qwen_baseline_mlx_testslice_results.json` | `results/current/baseline/qwen_baseline_mlx_testslice_normalized.json` | `results/current/baseline/qwen_baseline_testslice_execution_results_mlx.json` | `results/current/rag_vote/rag_vs_baseline_scores_mlx.csv` |
| RAG (K=10, FK-included) | 142/304 (46.7%) | `results/current/rag_vote/qwen_rag_mlx_fk_results.json` | `results/current/rag_vote/qwen_rag_mlx_fk_normalized.json` | see the caveat below | `results/current/rag_vote/rag_vs_baseline_scores_mlx.csv` |
| LoRA fine-tuned (23-db, 1000-iter) | 103/304 (33.9%) | `results/current/finetuned_1000_steps/finetuned_full304_23db_1000iter_results.json` | `results/current/finetuned_1000_steps/finetuned_full304_23db_1000iter_normalized.json` | `results/current/finetuned_1000_steps/finetuned_full304_23db_1000iter_execution_results.json` | `results/current/finetuned_1000_steps/finetuned_23db_scores_1000iter.csv` |

Later runs on the same 304 questions, also current:

| Run | Correct | Row-by-row results |
| --- | ---: | --- |
| RAG, closest example chooses the database | 149/304 (49.0%) | `results/current/rag_closest/qwen_rag_rank1_k10_execution_results.json` |
| gpt-4o, majority vote | 198/304 (65.1%) | `results/current/gpt4o_vote/qwen_rag_aoai_gpt4o_k10_execution_results.json` |
| gpt-4o, closest example | 212/304 (69.7%) | `results/current/gpt4o_closest/qwen_rag_aoai_gpt4o_rank1_k10_execution_results.json` |

Supporting inputs, all canonical:

| What | File |
| --- | --- |
| The 1,517-case reference corpus | `data/questions/reference_queries.json` |
| Executed gold results (all 1,517) | `data/questions/gold_results.json` |
| 304-case held-out test split | `data/questions/rag_test.json` |
| 1,213-case few-shot pool | `data/questions/rag_fewshot_pool.json` |
| RAG prompts at K=10, FK-included | `results/current/rag_vote/rag_prompts.json` |
| Schema cards (23 dbs, 161 collections) | `data/retrieval/schema_cards.json` |
| Baseline confidence/logprob run | `results/current/baseline/qwen_baseline_mlx_testslice_results_lp.json` |
| RAG self-consistency, k=5, T=0.7 | `results/current/rag_vote/qwen_rag_mlx_selfconsistency_k5.json` |
| Retrieval-ranking + reranking evaluation | `results/comparisons/retrieval/retrieval_eval.json` |
| Cross-encoder pair scores (both arms, cached) | `results/comparisons/retrieval/rerank_scores.json` |
| RAG K=10 FK-included, case-level execution (re-scored) | `results/current/rag_vote/qwen_rag_fk_k10_execution_results.json` |

---

## The RAG case-level caveat

RAG's published figure is 142/304 (46.7%), kept in
`results/current/rag_vote/rag_vs_baseline_scores_mlx.csv` (identical to `_mlx_fk.csv`).
The row-by-row file behind it was overwritten by a later experiment. Two files stand in for it:

- **`results/current/rag_vote/qwen_rag_fk_k10_execution_results.json`: 143/304.** The same model
  output, scored again later. The retrieval, reranking and gpt-4o comparisons use it.
- **`results/comparisons/rag_no_foreign_keys/qwen_rag_execution_results_mlx.json`: 141/304.** The
  run without foreign keys. The charts, the demo examples and the false-positive audit use it,
  because it was the only row-by-row file when they were made.

---

## Superseded: do not read these for a current number

Everything in `results/old/`. The folder names say why; the details are in
[`results/README.md`](results/README.md#old). Three things a file name alone would get wrong:

- `qwen_rag_mlx_results.json` (`results/old/rag_stale_prompts/`) looks like the main RAG run. It was
  generated from older prompts and differs from a rerun on 103 of 304 questions.
- `finetuned_full304_23db_*` without `_1000iter` (`results/old/finetuned_200_steps/`) is the
  200-step model, 73/304 (24.0%).
- `finetuned_23db_scores.csv` has no `_1000iter` in its name but **is** current. It is identical to
  `finetuned_23db_scores_1000iter.csv` (103/304). An earlier version of this page called it old.

---

## Figures

Current charts are in `results/current/figures/`, older ones in `results/old/figures/`. Not every
current chart has `_304` in its name, so go by the folder.

`results/current/figures/finetuned_23db_1000iter_loss_and_memory.png` cannot be redrawn from this
repository: its data (`fine_tuning/training_log_1000iter.txt`) is here, but the script never was.

---

## Verification and audit outputs

| File | Produced by |
| --- | --- |
| `results/current/checks/false_positive_audit.csv` | `python -m nl2mongo.evaluation.audit_false_positives` |
| `results/current/checks/sql_crosscheck.csv` | `python -m nl2mongo.evaluation.crosscheck_sql_gold` |

Every generation and prompt-build step also writes a sibling
`<name>.manifest.json` recording model, adapter, decoding settings, library
versions, git SHA, and a SHA-256 of the results file — see `src/nl2mongo/run_manifest.py`.
A manifest is the authority on how a specific file was produced; this document
is only the authority on which file to read.
