"""Where things live. Every script asks here instead of working it out itself.

data/questions   the questions, reference answers and the test/example split
data/retrieval   what the service needs to find similar examples
data/training    fine-tuning input
results/current, results/comparisons, results/old   one folder per run
results/new      where a run with a new file name lands
"""

import csv
import functools
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "data" / "questions"
RETRIEVAL = ROOT / "data" / "retrieval"
TRAINING = ROOT / "data" / "training"
RESULTS = ROOT / "results"


def result_file(name: str) -> Path:
    """The result file with this name, in whichever run folder holds it.

    A name that does not exist yet gives a path in results/new/."""
    found = sorted(p for d in ("results", "data", "outputs", "rag/data", "rag/outputs", "fine_tuning/outputs")
                   for p in (ROOT / d).rglob(name))
    if len(found) > 1:
        raise RuntimeError(f"{name} exists more than once: {[str(p.relative_to(ROOT)) for p in found]}")
    if found:
        return found[0]
    new = RESULTS / "new"
    new.mkdir(parents=True, exist_ok=True)
    return new / name


@functools.cache
def _moved() -> dict[str, str]:
    with (Path(__file__).parent / "moved_files.csv").open(encoding="utf-8") as f:
        return {row["old_path"]: row["new_path"] for row in csv.DictReader(f)}


def current_path(recorded: str) -> str:
    """Today's place of a path written down before the December 2026 move.

    Run records and saved outputs keep the path they were made with, because
    changing them would change published files."""
    return _moved().get(recorded, recorded)
