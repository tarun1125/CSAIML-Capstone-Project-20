# Data: the inputs

| Folder | What it holds |
|---|---|
| `questions/` | `reference_queries.json`: 1,517 questions with a hand-checked query. `gold_results.json`: the right rows for each. `rag_test.json`: the 304 test questions. `rag_fewshot_pool.json`: the other 1,213, used as examples and for training |
| `retrieval/` | The search index over the 1,213 examples, their text, and a description of each collection (`schema_cards.json`). The API service needs only this folder |
| `training/23_databases/` | Training input for the current fine-tuned model |
| `training/6_databases/` | Training input for the older 6-database model |

These files are frozen. `scripts/verify.py` fails if one changes, and a change needs the owner's approval.
The local database copies are in `database/`, which is not in git.
