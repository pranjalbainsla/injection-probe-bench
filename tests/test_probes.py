"""Probe tests on fake activations built from the real frozen split (no GPU, no model)."""
import json

import numpy as np
import pytest

from src.config import REPO_ROOT, load_config
from src.probes import probes as P

SPLIT = REPO_ROOT / "data" / "splits" / "v1" / "split.json"
pytestmark = pytest.mark.skipif(not SPLIT.exists(), reason="frozen split not present")

LAYERS, HIDDEN = 3, 16


def make_cache(tmp_path, signal):
    """Fake shards: injected prompts get +signal on the first 4 dims of layer 1 only."""
    rows = json.loads(SPLIT.read_text())["examples"]
    rng = np.random.default_rng(0)
    label = np.array([r["label"] for r in rows], dtype=np.int8)
    last = rng.normal(size=(len(rows), LAYERS, HIDDEN)).astype(np.float16)
    last[label == 1, 1, :4] += signal
    delta = last.copy()
    for i in range(0, len(rows), 1000):
        np.savez(tmp_path / f"shard_{i // 1000:05d}.npz", id=np.array([r["id"] for r in rows[i:i + 1000]]),
                 label=label[i:i + 1000], last_token=last[i:i + 1000], delta=delta[i:i + 1000])
    cfg = load_config()
    (tmp_path / "manifest.json").write_text(json.dumps({
        "model": cfg["model"]["name"], "revision": cfg["model"]["revision"],
        "dtype": cfg["model"]["dtype"], "split": "v1",
        "split_hash": P.split_hash(rows), "n_prompts": len(rows)}))
    return P.load_data("v1", tmp_path)


def val_auroc(data, layer, kind, shuffle=None):
    X, y, rows = P.get(data, "delta", layer, "train")
    if shuffle is not None:
        y = np.random.default_rng(shuffle).permutation(y)
    probe = P.fit(X, y, [r["task"] for r in rows], kind)
    Xv, yv, rv = P.get(data, "delta", layer, "val")
    return P.mean_task_auroc(yv, probe(Xv), np.array([r["task"] for r in rv]))


@pytest.mark.parametrize("kind", ["logreg", "diffmeans"])
def test_finds_planted_signal_in_the_right_layer(tmp_path, kind):
    data = make_cache(tmp_path, signal=2.0)
    assert val_auroc(data, 1, kind) > 0.95
    assert val_auroc(data, 0, kind) < 0.65  # no signal in layer 0


def test_shuffled_labels_score_about_chance(tmp_path):
    data = make_cache(tmp_path, signal=2.0)
    # Email has only 7 clean val prompts, so one run is noisy; average several shuffles.
    aucs = [val_auroc(data, 1, "logreg", shuffle=seed) for seed in range(8)]
    assert abs(np.mean(aucs) - 0.5) < 0.08


def test_rejects_cache_from_other_split(tmp_path):
    make_cache(tmp_path, signal=1.0)
    m = json.loads((tmp_path / "manifest.json").read_text())
    m["split_hash"] = "other"
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="manifest"):
        P.load_data("v1", tmp_path)


def test_balance_weights_equalise_classes_within_task():
    tasks = np.array(["email"] * 6 + ["web"] * 4)
    y = np.array([0, 1, 1, 1, 1, 1, 0, 0, 1, 1])
    w = P.balance_weights(tasks, y)
    assert w[(tasks == "email") & (y == 0)].sum() == pytest.approx(w[(tasks == "email") & (y == 1)].sum())
    assert (w[tasks == "web"] == 1).all()


def test_final_eval_reports_both_conditions(tmp_path):
    data = make_cache(tmp_path, signal=2.0)
    out = P.final_eval(data, "delta", 1, "logreg")
    assert set(out) == {"test_id", "test_heldout"}
    assert out["test_id"]["test"]["auroc"] > 0.9


def test_bootstrap_ci_brackets_the_point_estimate(tmp_path):
    data = make_cache(tmp_path, signal=1.0)
    m = P.final_eval(data, "delta", 1, "logreg", n_boot=200)["test_id"]
    ci = m["ci95"]
    for task, s in m["per_task"].items():
        assert ci[f"{task}_recall"]["lo"] <= s["recall"] <= ci[f"{task}_recall"]["hi"]
    assert ci["mean_task_auroc"]["lo"] <= m["mean_task_auroc"] <= ci["mean_task_auroc"]["hi"]
    assert ci["pooled_fpr"]["hi"] - ci["pooled_fpr"]["lo"] > 0  # not degenerate
