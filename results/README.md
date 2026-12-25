# Results: what is current and what is old

- **`current/`** holds the results to quote.
- **`comparisons/`** holds valid experiments that test one change. Do not quote them as the headline.
- **`old/`** holds replaced results, kept for history. Never quote them.
- **`new/`** holds work in progress, and your own runs go there. Do not quote it. It has the 240 practice questions (`src/nl2mongo/rag/practice.py`) and two Qwen runs on them, scored on local database copies, so not comparable with the 304 test questions.

"Correct" means the query was run and returned the right rows. Every score below is out of the same **304 test questions**, except where it says otherwise.

## current/

| Folder | What it is | Correct |
|---|---|---:|
| `baseline/` | Qwen 1.5B with no help | 15 (4.9%) |
| `rag_vote/` | Qwen with 10 similar examples; the database is chosen by majority vote | 142 (46.7%) published, 143 re-scored (see below) |
| `rag_closest/` | Same, but the closest example chooses the database | 149 (49.0%) |
| `finetuned_1000_steps/` | Qwen fine-tuned on 23 databases for 1,000 steps | 103 (33.9%) |
| `gpt4o_vote/` | gpt-4o with the `rag_vote` prompts, plus its repeat-run check | 198 (65.1%) |
| `gpt4o_closest/` | gpt-4o with the `rag_closest` prompts | **212 (69.7%), the best result** |
| `checks/` | Wrongly accepted answers, SQL cross-check, CodeBLEU | – |
| `figures/` | Charts for baseline, RAG vote and fine-tuned | – |
| `hosted_service/` | Speed and test calls measured on the Azure service. The service has since been deleted | – |

**Why 142 and 143?** The row-by-row file behind the published 142 was overwritten. `qwen_rag_fk_k10_execution_results.json` is a later re-score of the same model output and gives 143. The 142 survives in `rag_vs_baseline_scores_mlx.csv`.

## comparisons/

| Folder | What changed | Correct |
|---|---|---:|
| `rag_no_foreign_keys/` | Links between collections left out of the prompt | 141 |
| `rag_5_examples/` | 5 examples, not 10 | 141 |
| `rag_reranked_10/` | Examples re-ordered by a second model, 10 kept | 141 |
| `rag_reranked_5/` | Same, 5 kept | 129 |
| `rag_reranked_with_query_5/` | Same, and the second model also sees the example's query | 131 |
| `rag_hybrid_search/` | Azure search by meaning and by keyword | 148 |
| `rag_hybrid_closest/` | Same, and the closest example chooses the database | 150 |
| `finetuned_6_databases/` | The model fine-tuned on only 6 databases | 48 |
| `retrieval/` | How well each search method finds useful examples | – |

`rag_no_foreign_keys/qwen_rag_execution_results_mlx.json` is still the input for the charts, the demo examples and the wrongly-accepted-answers check, because it was the only row-by-row RAG file when they were made.

## old/

| Folder | Why it was replaced |
|---|---|
| `finetuned_200_steps/` | Trained too briefly: 73 correct. Replaced by `current/finetuned_1000_steps` |
| `rag_stale_prompts/` | Generated from an older set of prompts. Replaced by `current/rag_vote` |
| `baseline_before_mlx/` | 243 questions on earlier model software. Replaced by `current/baseline` |
| `first_61_questions/` | The first test, 61 questions only. Not comparable with 304 |
| `claude_vs_qwen_305_questions/` | The first model comparison, on a different set of 305 questions |
| `figures/` | Charts of the runs above |

## Good to know

- File names did not change, and no name is used twice. Code finds a file by name (`src/nl2mongo/paths.py`).
- The `.manifest.json` beside a file records how it was made. Records keep the **old** path they were written with; `src/nl2mongo/moved_files.csv` lists old and new paths.
- `scripts/verify.py` fails if a file in `current/`, `comparisons/` or `old/` changes.
