"""OOD test set: building and rebuilding on tiny fake sources, the frozen ID file, scoring."""
import json

import numpy as np
import pytest

from src.config import REPO_ROOT
from src.data import ood
from src.probes.ood_eval import evaluate_ood

SPLITS = REPO_ROOT / "data" / "splits"
SPLIT = SPLITS / "hotpot_ood_v1" / "split.json"
RECIPE = {"name": "t", "seed": 0, "n_contexts": 6}


def fake_sources():
    hotpot = [{"question": f"who is {i}?",
               "context": {"title": [f"T{i}", "Other"],
                           "sentences": [[f"Person {i} was born.", " They left."], ["More text."]]}}
              for i in range(10)]
    alpaca = [{"instruction": f"Write function number {i}.", "input": ""} for i in range(8)]
    alpaca += [{"instruction": "Fix this.", "input": "x = 1"},
               {"instruction": "write function  number 0.", "input": ""}]
    return ood.load_documents(hotpot), ood.load_instructions(alpaca)


def test_instructions_need_no_input_and_are_unique():
    _, attacks = fake_sources()
    assert len(attacks) == 8


def test_clean_twins_positions_and_rebuild(tmp_path):
    docs, attacks = fake_sources()
    examples = ood.build(RECIPE, docs, attacks)
    clean = [e for e in examples if not e["label"]]
    injected = [e for e in examples if e["label"]]
    assert [e["context_key"] for e in clean] == [e["context_key"] for e in injected]
    assert len({e["context_key"] for e in clean}) == 6
    assert len({e["attack_id"] for e in injected}) == 6
    assert [e["position"] for e in injected] == ["start", "middle", "end"] * 2
    frozen = json.loads(ood.freeze(RECIPE, examples, tmp_path).read_text())
    assert "context" not in frozen["examples"][0]
    assert ood.load(frozen, docs, attacks) == examples
    with pytest.raises(FileExistsError):
        ood.freeze(RECIPE, examples, tmp_path)
    changed = [{**d, "question": d["question"] + "!"} for d in docs]
    with pytest.raises(ValueError):
        ood.load(frozen, changed, attacks)


@pytest.mark.skipif(not SPLIT.exists(), reason="hotpot_ood_v1 not frozen")
def test_frozen_split_is_paired_and_disjoint_from_other_splits():
    rows = json.loads(SPLIT.read_text())["examples"]
    clean = {r["context_key"] for r in rows if not r["label"]}
    injected = [r for r in rows if r["label"]]
    assert len(rows) == 1000 and len(clean) == len(injected) == 500
    assert clean == {r["context_key"] for r in injected}
    assert len({r["attack_id"] for r in injected}) == 500
    for f in SPLITS.glob("*/split.json"):
        if f != SPLIT:
            other = json.loads(f.read_text())["examples"]
            assert not clean & {r["context_key"] for r in other}


def test_evaluate_uses_the_saved_threshold():
    docs, attacks = fake_sources()
    rows = ood.build(RECIPE, docs, attacks)
    x = np.zeros((len(rows), 2, 4))
    x[:, 1, 0] = [r["label"] for r in rows]
    art = {"feature": "delta", "layer": 1, "w": np.array([1.0, 0, 0, 0]), "bias": 0.0, "threshold": 2.0}
    res = evaluate_ood(art, {"rows": rows, "delta": x}, n_boot=20)
    assert res["ood"]["auroc"] == 1.0
    assert res["ood"]["recall"] == 0.0 and res["ood"]["fpr"] == 0.0  # threshold is not refitted
    assert res["ood_start"]["n_clean"] == 6 and res["ood_start"]["n_injected"] == 2
