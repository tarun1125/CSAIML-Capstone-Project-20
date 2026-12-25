# Files are found by name, and run records point at places that have since moved
# (src/nl2mongo/moved_files.csv). These tests keep both working.
import csv
from collections import Counter

import pytest

from nl2mongo import paths


def test_every_moved_file_is_at_its_new_place_and_not_the_old_one():
    with (paths.ROOT / "src/nl2mongo/moved_files.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 196
    assert [r for r in rows if not (paths.ROOT / r["new_path"]).exists()] == []
    assert [r for r in rows if (paths.ROOT / r["old_path"]).exists()] == []
    assert all(paths.current_path(r["old_path"]) == r["new_path"] for r in rows)


def test_a_path_that_never_moved_is_returned_as_it_is():
    assert paths.current_path("results/new/mine.json") == "results/new/mine.json"


def test_result_names_are_unique():
    names = Counter(p.name for p in paths.RESULTS.rglob("*") if p.is_file())
    assert [n for n, count in names.items() if count > 1 and not n.startswith(".")] == []


def test_result_file_finds_makes_and_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(paths, "RESULTS", tmp_path / "results")
    old = tmp_path / "results/old/run/a.json"
    old.parent.mkdir(parents=True)
    old.write_text("[]")
    assert paths.result_file("a.json") == old
    assert paths.result_file("b.json") == tmp_path / "results/new/b.json"
    (tmp_path / "results/new").mkdir()
    (tmp_path / "results/new/a.json").write_text("[]")
    with pytest.raises(RuntimeError, match="more than once"):
        paths.result_file("a.json")


def test_every_result_folder_is_explained():
    readme = (paths.RESULTS / "README.md").read_text(encoding="utf-8")
    for status in ("current", "comparisons", "old"):
        section = readme.split(f"\n## {status}/", 1)[1].split("\n## ", 1)[0]
        for folder in (paths.RESULTS / status).iterdir():
            if folder.is_dir():
                assert f"| `{folder.name}/` |" in section, folder
