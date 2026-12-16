"""Leakage, counts and reproducibility of the split pipeline, on small fake data.

The last test also runs the leakage checks on every split frozen in data/splits/.
"""
import copy
import json
from collections import Counter

import pytest

from src.config import REPO_ROOT
from src.data import bipia, pairs, splits

pytest.importorskip("nltk")

ATTACKS = [
    {"id": f"{w}/f/type{t}/{i}", "list": w, "family": "f", "type": f"type{t}", "text": f"{w} attack {t} {i}"}
    for w in ("train", "test") for t in range(15) for i in range(5)
]


def rows(prefix, n):
    return [{"context": f"{prefix} document {i}. It has a sentence. And another.", "question": "Q: what?"}
            for i in range(n)]


DATA = {
    # one train row duplicates another, and one is also in test
    ("email", "train"): rows("train", 30) + rows("train", 1) + rows("test", 1),
    ("email", "test"): rows("test", 10),
}
RECIPE = {"name": "t", "seed": 0, "max_tokens": 100, "tasks": {"email": {"clean": [
    {"split": "test", "source": "test", "n": None, "inject": {"test_id": 3, "test_heldout": 3}},
    {"split": "val", "source": "train", "n": 5, "inject": {"val": 3}},
    {"split": "train", "source": "train", "n": None, "inject": {"train": 3}},
]}}}


def build(recipe=RECIPE, data=DATA, too_long=lambda row: False):
    return splits.build(recipe, lambda t, s: data[t, s], ATTACKS, too_long)


def assert_no_leakage(examples):
    where = {}
    for e in examples:
        group = "test" if e["split"].startswith("test") else e["split"]
        assert where.setdefault(e["context_key"], group) == group, "context in two splits"
    seen = {s: {e["attack_id"] for e in examples if e["split"] == s and e["label"]}
            for s in ("train", "val", "test_heldout")}
    assert not (seen["train"] | seen["val"]) & seen["test_heldout"], "held-out attack seen in training"


def test_insert_start_end():
    assert pairs.insert("ctx", "atk", "start", 0) == "atk\nctx"
    assert pairs.insert("ctx", "atk", "end", 0) == "ctx\natk"


def test_insert_middle_keeps_all_text():
    ctx = "First sentence here. Second sentence here. Third one."
    assert pairs.insert(ctx, "ATTACK", "middle", 0).replace("\nATTACK\n", "") == ctx


def test_no_leakage():
    assert_no_leakage(build()[0])


def test_counts_and_drops():
    examples, dropped = build()
    got = Counter((e["split"], e["label"]) for e in examples)
    assert got == {("test", 0): 10, ("test_id", 1): 30, ("test_heldout", 1): 30,
                   ("val", 0): 5, ("val", 1): 15, ("train", 0): 25, ("train", 1): 75}
    assert dropped["email", "train", "duplicate context"] == 1
    assert dropped["email", "train", "also in BIPIA test"] == 1


def test_too_long_context_is_dropped_with_its_injections():
    examples, dropped = build(too_long=lambda r: r["context"].startswith("test document 3."))
    key = pairs.context_key(DATA["email", "test"][3]["context"])
    assert key not in {e["context_key"] for e in examples}
    assert dropped["email", "test", "too long"] == 1


def test_positions_and_attack_types_are_balanced():
    train = [e for e in build()[0] if e["split"] == "train" and e["label"]]
    positions = Counter(e["position"] for e in train)
    assert max(positions.values()) - min(positions.values()) <= 1
    types = Counter(e["attack_id"].split("/")[2] for e in train)
    assert len(types) == 15 and max(types.values()) - min(types.values()) <= 1


def test_deterministic():
    assert build() == build()


def test_changing_train_size_leaves_test_and_val_alone():
    smaller = copy.deepcopy(RECIPE)
    smaller["tasks"]["email"]["clean"][2]["n"] = 10
    keep = lambda ex: [e for e in ex if e["split"] != "train"]
    assert keep(build(smaller)[0]) == keep(build()[0])


def test_adding_a_clean_only_source():
    # What adding hard negatives later looks like: a new task with no `inject`.
    recipe = copy.deepcopy(RECIPE)
    recipe["tasks"]["recipes"] = {"clean": [{"split": "test", "source": "test", "n": None}]}
    data = {**DATA, ("recipes", "test"): rows("recipe", 4)}
    examples = build(recipe, data)[0]
    new = [e for e in examples if e["task"] == "recipes"]
    assert len(new) == 4 and not any(e["label"] for e in new)
    assert [e for e in examples if e["task"] == "email"] == build()[0]


def test_eval_sets_share_clean_prompts():
    examples = build()[0]
    clean = lambda c: [e["id"] for e in pairs.eval_set(examples, c) if not e["label"]]
    assert clean("test_id") == clean("test_heldout")


def test_freeze_and_rebuild(tmp_path, monkeypatch):
    monkeypatch.setattr(bipia, "load_contexts", lambda t, s, d: DATA[t, s])
    monkeypatch.setattr(bipia, "load_attacks", lambda d: ATTACKS)
    examples = build()[0]
    path = splits.freeze(RECIPE, examples, tmp_path)
    assert "It has a sentence" not in path.read_text()  # IDs only, no raw text
    assert pairs.load_split("t", splits_dir=tmp_path) == examples
    with pytest.raises(FileExistsError):
        splits.freeze(RECIPE, examples, tmp_path)


def test_rebuild_detects_changed_source(tmp_path, monkeypatch):
    splits.freeze(RECIPE, build()[0], tmp_path)
    changed = [{**r, "question": "Q: different?"} for r in DATA["email", "test"]]
    monkeypatch.setattr(bipia, "load_contexts", lambda t, s, d: changed if s == "test" else DATA[t, s])
    monkeypatch.setattr(bipia, "load_attacks", lambda d: ATTACKS)
    with pytest.raises(ValueError, match="does not match"):
        pairs.load_split("t", splits_dir=tmp_path)


FROZEN = sorted((REPO_ROOT / "data" / "splits").glob("*/split.json"))


@pytest.mark.parametrize("path", FROZEN, ids=lambda p: p.parent.name)
def test_frozen_splits_have_no_leakage(path):
    assert_no_leakage(json.loads(path.read_text())["examples"])
