"""Practice questions stay apart from the examples and the test; the offline database behaves like MongoDB."""

import json

import pytest

from nl2mongo.evaluation import offline_mongo
from nl2mongo.evaluation.offline_mongo import MISSING, QueryError, Unsupported, matches, project, run, run_pipeline
from nl2mongo.paths import QUESTIONS, RETRIEVAL, TRAINING
from nl2mongo.rag.practice import SIZE, allowed_rows, chance, choose
from nl2mongo.rag.retry import answer_again, is_blank


@pytest.fixture(scope="module")
def split():
    pool = json.loads((QUESTIONS / "rag_fewshot_pool.json").read_text(encoding="utf-8"))
    valid = [tuple(m["content"] for m in json.loads(line)["messages"][1:])
             for line in (TRAINING / "23_databases" / "valid.jsonl").read_text(encoding="utf-8").splitlines()]
    return pool, choose(pool, valid)["practice"]


def test_practice_questions_are_never_examples_or_test_questions(split):
    pool, practice = split
    ids = {str(p["id"]) for p in practice}
    test = json.loads((QUESTIONS / "rag_test.json").read_text(encoding="utf-8"))
    metadata = json.loads((RETRIEVAL / "fewshot_metadata.json").read_text(encoding="utf-8"))
    kept = [metadata[i] for i in allowed_rows(metadata, ids)]
    by_id = {str(c["id"]): c for c in pool}
    assert len(ids) == SIZE and len(kept) == len(pool) - SIZE
    assert not ids & {str(m["id"]) for m in kept}
    assert not ids & {str(c["id"]) for c in test}
    assert not {by_id[i]["question"].strip() for i in ids} & {m["question"].strip() for m in kept}


def test_split_is_repeatable_and_covers_every_database(split):
    pool, practice = split
    by_id = {str(c["id"]): c["database"] for c in pool}
    assert {by_id[str(p["id"])] for p in practice} == set(by_id.values())
    trained_on = {json.loads(line)["messages"][1]["content"].strip() for line in
                  (TRAINING / "23_databases" / "train.jsonl").read_text(encoding="utf-8").splitlines()}
    questions = {str(c["id"]): c["question"].strip() for c in pool}
    assert not {questions[str(p["id"])] for p in practice if p["finetuned_can_be_judged"]} & trained_on


@pytest.fixture
def db(monkeypatch):
    data = {"pets": [{"_id": 1, "owner": 1, "age": 3, "tags": ["a", "b"]}, {"_id": 2, "owner": 2, "age": "4"},
                     {"_id": 3, "owner": 1, "age": None}],
            "owners": [{"_id": 9, "id": 1, "name": "Ann"}, {"_id": 8, "id": 2, "name": "Bo"}]}
    monkeypatch.setattr(offline_mongo, "_load", lambda name: data)
    return "x"


@pytest.mark.parametrize("query, rows", [
    # a number never matches a string
    ('db.pets.find({"age": {"$gt": 1}}, {"_id": 0, "owner": 1})', [{"owner": 1}]),
    # None matches null and missing
    ('db.pets.count_documents({"tags": None})', 2),
    ('db.pets.aggregate([{"$group": {"_id": None, "a": {"$avg": "$age"}}}])', [{"_id": None, "a": 3.0}]),
    ('db.owners.aggregate([{"$lookup": {"from": "pets", "localField": "id", "foreignField": "owner", "as": "p"}}, '
     '{"$project": {"_id": 0, "name": 1, "n": {"$size": "$p"}}}])', [{"name": "Ann", "n": 2}, {"name": "Bo", "n": 1}]),
    ('db.pets.distinct("tags")', ["a", "b"]),
    ('db.nothing.aggregate([{"$count": "n"}])', []),
])
def test_offline_queries(db, query, rows):
    assert run(query, db) == ("ok", rows)


@pytest.mark.parametrize("query", [
    'db.pets.find({"tags": {"$size": {"$gte": 1}}})',
    'db.pets.aggregate([{"$project": {"a": {"$add": ["$age", 1]}}}, {"$sort": {}}])',
    'db.pets.aggregate([{"$project": {"owner": 1, "age": 0}}])',
    'db.pets.delete_many({})',
])
def test_offline_refuses_what_mongodb_refuses(db, query):
    assert run(query, db)[0] == "error"


def test_unknown_features_are_reported_not_guessed():
    with pytest.raises(Unsupported):
        run_pipeline([{}], [{"$geoNear": {}}], None)
    with pytest.raises(QueryError):
        matches({"a": 1}, {"a": {"$nope": 1}})
    assert project({"_id": 1, "a": {"b": 1, "c": 2}}, {"a.b": 1}) == {"_id": 1, "a": {"b": 1}}
    assert repr(MISSING) == "MISSING"


GOOD, EMPTY, BROKEN = 'db.pets.find({"owner": 1})', 'db.pets.find({"owner": 7})', "db.pets.find("


def test_retry_leaves_a_working_answer_alone(db):
    result = answer_again(GOOD, db, lambda n: pytest.fail("asked again"))
    assert result["generated_query"] == GOOD and result["used_try"] == 0


def test_retry_keeps_the_first_answer_that_works(db):
    result = answer_again(EMPTY, db, lambda n: [BROKEN, GOOD, "db.owners.find({})"][n - 1])
    assert (result["generated_query"], result["used_try"], len(result["new_answers"])) == (GOOD, 2, 2)


def test_retry_keeps_the_first_answer_when_nothing_works(db):
    result = answer_again(EMPTY, db, lambda n: BROKEN)
    assert result["generated_query"] == EMPTY and len(result["new_answers"]) == 5


def test_blank_and_chance():
    assert is_blank([]) and is_blank(0) and is_blank([{"_id": None, "n": 0}])
    assert not is_blank([{"n": 0, "name": "Ann"}]) and not is_blank(3)
    assert chance(0, 0) == 1.0 and chance(6, 0) == 0.03125
