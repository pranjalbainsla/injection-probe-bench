import numpy as np

from src.probes import artifact as A
from src.probes import probes as P


def fake_data(n=200, layers=3, hidden=16, seed=0):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    rows = [{"id": f"r{i}", "split": "train" if i < n // 2 else "val", "label": int(y[i]),
             "task": "web", "attack_family": "encoding" if y[i] and i % 4 == 1 else "targeted_harm"}
            for i in range(n)]
    X = rng.normal(size=(n, layers, hidden)) + y[:, None, None] * 1.5
    return {"rows": rows, "last_token": X.astype(np.float16), "delta": X.astype(np.float16)}


def test_artifact_scores_equal_the_trained_probe(tmp_path):
    data = fake_data()
    art = A.build(data, "t", "last_token", 1)
    path = A.save(art, tmp_path)
    loaded = A.load(path)
    X, _, _ = P.get(data, "last_token", 1, "val")
    probe = P.fit(*P.get(data, "last_token", 1, "train")[:2],
                  [r["task"] for r in P.get(data, "last_token", 1, "train")[2]], "logreg")
    np.testing.assert_allclose(A.score(loaded, data["last_token"][100:].astype(np.float32)),
                               probe(X), rtol=1e-4, atol=1e-4)


def test_holdout_artifact_is_trained_without_the_family():
    data = fake_data()
    full = A.build(data, "a", "last_token", 1)
    held = A.build(data, "b", "last_token", 1, holdout="encoding")
    assert held["holdout_family"] == "encoding" and held["weights"] != full["weights"]
