"""CPU smoke test on fake activations: fit a linear probe, score, evaluate.

scikit-learn in brief: a model object has .fit(X, y) to learn from features X
(one row per prompt) and labels y, and .decision_function(X) to return one
score per row (higher = more likely class 1).
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.eval.harness import evaluate


def fake_activations(rng, n, dim=32):
    y = np.tile([0, 1], n // 2)
    X = rng.normal(size=(n, dim))
    X[:, 0] += 3.0 * y  # plant the signal in one direction
    return X, y


def as_table(y, scores):
    return pd.DataFrame({
        "task": "fake", "label": y, "score": scores,
        "seconds": 0.0, "extra_tokens": 0, "extra_forward_passes": 0,
    })


def test_probe_finds_planted_signal():
    rng = np.random.default_rng(0)
    X_train, y_train = fake_activations(rng, 2000)
    X_val, y_val = fake_activations(rng, 2000)
    X_test, y_test = fake_activations(rng, 2000)
    probe = LogisticRegression().fit(X_train, y_train)
    out = evaluate(
        as_table(y_val, probe.decision_function(X_val)),
        as_table(y_test, probe.decision_function(X_test)),
        target_fpr=0.01,
    )
    assert out["test"]["auroc"] > 0.95
    assert out["test"]["recall"] > 0.5


def test_shuffled_labels_give_auroc_about_half():
    # One shuffle can land well off 0.5 by luck, so average over 30.
    rng = np.random.default_rng(0)
    X_train, y_train = fake_activations(rng, 2000)
    X_test, y_test = fake_activations(rng, 2000)
    aurocs = []
    for _ in range(30):
        probe = LogisticRegression().fit(X_train, rng.permutation(y_train))
        scores = probe.decision_function(X_test)
        out = evaluate(as_table(y_test, scores), as_table(y_test, scores), 0.01)
        aurocs.append(out["test"]["auroc"])
    assert np.mean(aurocs) == pytest.approx(0.5, abs=0.1)
