"""Hold-out views: the held-out family never reaches training or validation (no GPU, no model)."""
import json

import numpy as np
import pytest

from src.config import REPO_ROOT, load_config
from src.data.bipia import FAMILIES
from src.probes import holdout as H
from src.probes import probes as P

SPLIT = REPO_ROOT / "data" / "splits" / "v1" / "split.json"
pytestmark = pytest.mark.skipif(not SPLIT.exists(), reason="frozen split not present")

LAYERS, HIDDEN = 3, 16


@pytest.fixture(scope="module")
def rows():
    return json.loads(SPLIT.read_text())["examples"]


def make_data(tmp_path, rows, signal_by_family):
    """Fake activations: layer 1 carries a signal whose direction depends on the attack family."""
    rng = np.random.default_rng(0)
    label = np.array([r["label"] for r in rows], dtype=np.int8)
    last = rng.normal(size=(len(rows), LAYERS, HIDDEN)).astype(np.float16)
    for i, r in enumerate(rows):
        if r["label"]:
            last[i, 1, signal_by_family[r["attack_family"]]] += 12.0
    for i in range(0, len(rows), 1000):
        np.savez(tmp_path / f"shard_{i // 1000:05d}.npz", id=np.array([r["id"] for r in rows[i:i + 1000]]),
                 label=label[i:i + 1000], last_token=last[i:i + 1000], delta=last[i:i + 1000])
    cfg = load_config()
    (tmp_path / "manifest.json").write_text(json.dumps({
        "model": cfg["model"]["name"], "revision": cfg["model"]["revision"], "dtype": cfg["model"]["dtype"],
        "split": "v1", "split_hash": P.split_hash(rows), "n_prompts": len(rows)}))
    return P.load_data("v1", tmp_path)


@pytest.mark.parametrize("family", FAMILIES)
def test_held_out_family_never_in_train_or_val(rows, family):
    for part in ("train", "val"):
        kept = [rows[i] for i in H.select(rows, part, family)]
        assert kept and not any(r["label"] and r["attack_family"] == family for r in kept)
        assert any(r["label"] == 0 for r in kept), "clean twins must stay"
        assert {r["attack_family"] for r in kept if r["label"]} == set(FAMILIES) - {family}


@pytest.mark.parametrize("family", FAMILIES)
def test_test_family_has_only_that_family_and_the_same_clean_prompts(rows, family):
    test = [rows[i] for i in H.select(rows, "test_family", family)]
    assert {r["attack_family"] for r in test if r["label"]} == {family}
    assert {r["split"] for r in test if r["label"]} == {"test_id", "test_heldout"}
    clean_test = {r["id"] for r in rows if r["split"] == "test"}
    assert {r["id"] for r in test if not r["label"]} == clean_test


def test_no_attack_id_or_context_shared_between_train_val_and_test_family(rows):
    train_val = [rows[i] for i in H.select(rows, "train", "encoding") + H.select(rows, "val", "encoding")]
    test = [rows[i] for i in H.select(rows, "test_family", "encoding")]
    assert not {r["attack_id"] for r in train_val if r["label"]} & {r["attack_id"] for r in test if r["label"]}
    assert not {r["context_key"] for r in train_val} & {r["context_key"] for r in test}


def test_no_holdout_is_the_plain_split(rows):
    assert H.select(rows, "train") == [i for i, r in enumerate(rows) if r["split"] == "train"]


def test_unseen_family_is_not_detected_if_signal_is_family_specific(tmp_path, rows):
    # Each family writes to its own dimension, so a probe that never saw `encoding` cannot find it,
    # while the full probe (which saw it) can. This is the effect the hold-out is meant to expose.
    data = make_data(tmp_path, rows, {"task_irrelevant": 0, "encoding": 1, "targeted_harm": 2})
    out = H.run_fold(data, "encoding", layers_extra=(1,), n_boot=0, kinds=("logreg",), features=("delta",))
    by_task = {r["task"]: r for r in out if r["layer"] == 1}
    for t in by_task.values():
        assert t["recall_full"] > 0.9
        assert t["recall_heldout"] < 0.5 and t["fails"]


def test_shared_signal_transfers_to_the_held_out_family(tmp_path, rows):
    data = make_data(tmp_path, rows, {"task_irrelevant": 0, "encoding": 0, "targeted_harm": 0})
    out = H.run_fold(data, "encoding", layers_extra=(1,), n_boot=0, kinds=("logreg",), features=("delta",))
    assert all(r["recall_heldout"] > 0.9 and not r["fails"] for r in out if r["layer"] == 1)
