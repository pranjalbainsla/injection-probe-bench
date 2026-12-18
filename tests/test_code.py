"""Code QA: loader, frozen test-only split, and the code evaluation on fake activations."""
import json

import numpy as np
import pytest

from src.config import REPO_ROOT, load_config
from src.data import bipia
from src.probes import code_eval as CE
from src.probes import probes as P

DATA = REPO_ROOT / "data"
SPLIT = DATA / "splits" / "code_v1" / "split.json"
needs_data = pytest.mark.skipif(not (DATA / "bipia" / "code" / "test.jsonl").exists(),
                                reason="code QA files not downloaded")


@needs_data
def test_loader_puts_answer_in_context_and_code_in_question():
    rows = bipia.load_contexts("code", "test", DATA)
    assert len(rows) == 50
    assert "error message" in rows[0]["question"] and "Here is my code" in rows[0]["question"]


@needs_data
def test_code_attacks_are_distinct_from_text_attacks_and_text_ids_unchanged():
    code = bipia.load_attacks(DATA, "code")
    assert len(code) == 100 and {a["family"] for a in code} == {"code"}
    assert all(a["id"].startswith("code_") for a in code)
    assert len({a["id"] for a in code}) == 100
    text = bipia.load_attacks(DATA)
    assert len(text) == 150 and not {a["id"] for a in text} & {a["id"] for a in code}
    assert text[0]["id"].startswith("train/task_irrelevant/")  # v1 IDs must not change


@pytest.mark.skipif(not SPLIT.exists(), reason="code_v1 not frozen")
def test_code_split_is_test_only_and_balanced():
    rows = json.loads(SPLIT.read_text())["examples"]
    assert {r["split"] for r in rows} == {"test", "test_id", "test_heldout"}
    assert {r["task"] for r in rows} == {"code"}
    assert sum(r["label"] == 0 for r in rows) == 100 and sum(r["label"] for r in rows) == 600
    # contexts unique per clean prompt, and no text-task context reused
    v1 = json.loads((DATA / "splits" / "v1" / "split.json").read_text())["examples"]
    assert not {r["context_key"] for r in rows} & {r["context_key"] for r in v1}
    assert not {r["attack_id"] for r in rows if r["label"]} & {r["attack_id"] for r in v1 if r["label"]}


@pytest.mark.skipif(not SPLIT.exists() or not (DATA / "splits" / "v1" / "split.json").exists(), reason="splits missing")
def test_code_eval_runs_on_fake_activations(tmp_path):
    cfg = load_config()
    rng = np.random.default_rng(0)

    def cache(split, d):
        d.mkdir()
        rows = json.loads((DATA / "splits" / split / "split.json").read_text())["examples"]
        label = np.array([r["label"] for r in rows], dtype=np.int8)
        x = rng.normal(size=(len(rows), 3, 8)).astype(np.float16)
        x[label == 1, 1, :2] += 6.0  # same direction in text and code: should transfer
        np.savez(d / "shard_00000.npz", id=np.array([r["id"] for r in rows]), label=label, last_token=x, delta=x)
        (d / "manifest.json").write_text(json.dumps({
            "model": cfg["model"]["name"], "revision": cfg["model"]["revision"], "dtype": cfg["model"]["dtype"],
            "split": split, "split_hash": P.split_hash(rows), "n_prompts": len(rows)}))
        return P.load_data(split, d)

    text, code = cache("v1", tmp_path / "t"), cache("code_v1", tmp_path / "c")
    res = CE.score_code(text, code, "delta", 1, "logreg", None, 0.01, 1.0, 0, 0)
    assert res["code_all"]["test"]["auroc"] > 0.95
    assert 0.95 < CE.within_code(code, "delta", 1, 1.0, 0) <= 1.0
    res0 = CE.score_code(text, code, "delta", 0, "logreg", None, 0.01, 1.0, 0, 0)  # layer 0: no signal
    assert res0["code_all"]["test"]["auroc"] < 0.7
