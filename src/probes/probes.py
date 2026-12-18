"""Probe building blocks: load cached activations, fit a probe, score, and evaluate.

Kept small on purpose, so you can import these in a notebook and try things:

    from src.probes.probes import *
    data = load_data("v1", "data/activations/v1")
    X, y, rows = get(data, "delta", layer=16, part="train")
    probe = fit(X, y, tasks=[r["task"] for r in rows], kind="logreg")
    scores = probe(get(data, "delta", 16, "val")[0])

Two probe kinds:
    logreg      logistic regression on standardised features (the main probe)
    diffmeans   direction = mean(injected) - mean(clean); score = dot product (cheap baseline)
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.config import REPO_ROOT, load_config
from src.eval.harness import evaluate
from src.eval.metrics import auroc

FEATURES = ["last_token", "delta"]

# Which rows of the split make up each "part". Clean test prompts are shared by both
# test conditions; only the injected prompts differ (same contexts, different attacks).
PARTS = {
    "train": ["train"],
    "val": ["val"],
    "test_id": ["test", "test_id"],
    "test_heldout": ["test", "test_heldout"],
}


# ---------------------------------------------------------------- loading

def split_hash(records: list) -> str:
    """Same formula as src.extract.run.split_hash (copied so loading needs no torch)."""
    return hashlib.sha256("\n".join(r["id"] for r in records).encode()).hexdigest()


def load_data(split: str, act_dir, data_dir=REPO_ROOT / "data") -> dict:
    """Join the frozen split with the cached activations, aligned by prompt ID.

    Refuses to load if the cache was made from a different split or model.
    Returns {"rows": [split records], "last_token": [N, layers, hidden], "delta": ...}.
    """
    act_dir = Path(act_dir)
    frozen = json.loads((Path(data_dir) / "splits" / split / "split.json").read_text())
    rows = frozen["examples"]

    # Manifest check (a cheap version of load_cache: no tokenizer needed on your Mac).
    manifest = json.loads((act_dir / "manifest.json").read_text())
    cfg = load_config()
    expected = {
        "model": cfg["model"]["name"], "revision": cfg["model"]["revision"],
        "dtype": cfg["model"]["dtype"], "split": split,
        "split_hash": split_hash(rows), "n_prompts": len(rows),
    }
    bad = [k for k, v in expected.items() if manifest.get(k) != v]
    if bad:
        raise ValueError(f"cache manifest does not match config/split on: {bad}")

    # Stack all shards, then reorder so row i of the arrays is row i of the split.
    parts = {"id": [], "label": [], "last_token": [], "delta": []}
    for path in sorted(act_dir.glob("shard_*.npz")):
        with np.load(path) as z:
            for k in parts:
                parts[k].append(z[k])
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    if len(arrays["id"]) != len(rows):
        raise ValueError(f"cache has {len(arrays['id'])} prompts, split has {len(rows)}: "
                         "some shards are missing")
    position = {pid: i for i, pid in enumerate(arrays["id"])}
    order = np.array([position[r["id"]] for r in rows])  # KeyError = ID not in cache
    if not (arrays["label"][order] == np.array([r["label"] for r in rows])).all():
        raise ValueError("cached labels disagree with the split")
    return {"rows": rows,
            "last_token": arrays["last_token"][order],
            "delta": arrays["delta"][order]}


def get(data: dict, feature: str, layer: int, part: str):
    """(X, y, rows) for one feature at one layer for one part (train/val/test_id/test_heldout)."""
    idx = [i for i, r in enumerate(data["rows"]) if r["split"] in PARTS[part]]
    rows = [data["rows"][i] for i in idx]
    X = data[feature][idx, layer, :].astype(np.float32)  # fp16 on disk -> float32 for sklearn
    y = np.array([r["label"] for r in rows])
    return X, y, rows


# ---------------------------------------------------------------- fitting

def balance_weights(tasks, y) -> np.ndarray:
    """Per-example weights so that, inside each task, clean and injected count equally.

    Email has 27 clean vs 135 injected in train; without this the probe can learn
    "email -> probably injected". Web/summarisation are already 1:1, so they get weight 1.
    """
    tasks, y = np.asarray(tasks), np.asarray(y)
    w = np.ones(len(y))
    for t in np.unique(tasks):
        for label in (0, 1):
            mask = (tasks == t) & (y == label)
            if mask.any():
                w[mask] = (tasks == t).sum() / (2 * mask.sum())
    return w


def fit(X, y, tasks, kind="logreg", C=1.0, seed=0):
    """Train a probe; returns a function mapping features [n, hidden] -> scores [n]."""
    if kind == "diffmeans":
        direction = X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)
        return lambda X_new: X_new @ direction

    if kind == "logreg":
        # StandardScaler: rescale each feature to mean 0, std 1 (fit on train only).
        # Without it, a few huge-magnitude dimensions in LLM activations dominate.
        scaler = StandardScaler().fit(X)
        # LogisticRegression: learns one weight per feature; C is the inverse strength of
        # L2 regularisation (smaller C = simpler probe). Needed: 3584 features, ~1k rows.
        clf = LogisticRegression(C=C, max_iter=2000, random_state=seed)
        # sample_weight tells .fit how much each row counts (see balance_weights).
        clf.fit(scaler.transform(X), y, sample_weight=balance_weights(tasks, y))
        # decision_function = the raw logit (w.x + b); higher = more likely injected.
        def score(X_new):
            return clf.decision_function(scaler.transform(X_new))

        # Fold the scaler into one weight vector so the probe is "x @ w + b" (used when
        # saving a probe to a small file): (x - mean)/scale @ coef + b0 = x @ w + b.
        w = clf.coef_[0] / scaler.scale_
        score.linear = {"w": w, "b": float(clf.intercept_[0] - scaler.mean_ @ w)}
        return score

    raise ValueError(kind)


# ---------------------------------------------------------------- evaluating

def mean_task_auroc(y, scores, tasks) -> float:
    """Unweighted mean of per-task AUROCs (the pooled AUROC is flattered by task mix)."""
    tasks = np.asarray(tasks)
    return float(np.mean([auroc(y[tasks == t], scores[tasks == t]) for t in np.unique(tasks)]))


def score_table(y, scores, tasks, seconds=0.0) -> pd.DataFrame:
    """The table `evaluate()` expects. The probe adds no tokens and no forward pass."""
    # pd.DataFrame(dict) builds a table, one column per key; a single number repeats down.
    return pd.DataFrame({"task": tasks, "label": y, "score": scores, "seconds": seconds,
                         "extra_tokens": 0, "extra_forward_passes": 0})


def bootstrap_ci(test: pd.DataFrame, keys, threshold: float, n_boot=1000, seed=0) -> dict:
    """95% confidence intervals by resampling CONTEXTS (not prompts) with replacement.

    A clean prompt and the injected prompts built from the same context travel together,
    so the CI reflects that the real sample size is the number of contexts. The threshold
    is held fixed (it was chosen on validation); only the test sample is resampled.
    Resampling is done with weights: a context drawn 3 times gets weight 3 on its rows.
    """
    from sklearn.metrics import roc_auc_score
    y, s = test["label"].to_numpy(), test["score"].to_numpy()
    tasks = test["task"].to_numpy()
    flagged = s > threshold
    # np.unique(..., return_inverse=True) numbers the contexts 0..K-1 for each row.
    uniq, ctx = np.unique(np.asarray(keys), return_inverse=True)
    rng = np.random.default_rng(seed)

    def wmean(mask, w):  # weighted share of flagged among rows in `mask`
        return float((w * flagged)[mask].sum() / w[mask].sum()) if w[mask].sum() > 0 else np.nan

    def one(w):
        res = {"pooled_recall": wmean(y == 1, w), "pooled_fpr": wmean(y == 0, w)}
        aucs = []
        for t in np.unique(tasks):
            m = tasks == t
            res[f"{t}_recall"], res[f"{t}_fpr"] = wmean(m & (y == 1), w), wmean(m & (y == 0), w)
            if w[m & (y == 1)].sum() > 0 and w[m & (y == 0)].sum() > 0:
                aucs.append(roc_auc_score(y[m], s[m], sample_weight=w[m]))
                res[f"{t}_auroc"] = aucs[-1]
        res["mean_task_auroc"] = float(np.mean(aucs))
        return res

    draws = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        draws.append(one(counts[ctx].astype(float)))
    out = {}
    for k in draws[0]:
        v = np.array([d.get(k, np.nan) for d in draws])
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        out[k] = {"lo": float(lo), "hi": float(hi)}
    out["n_contexts"] = int(len(uniq))
    return out


def final_eval(data, feature, layer, kind, target_fpr=0.01, C=1.0, seed=0, n_boot=1000) -> dict:
    """Train on train, pick the 1% FPR threshold on val, report both test conditions (+ CIs)."""
    import time
    X, y, rows = get(data, feature, layer, "train")
    probe = fit(X, y, [r["task"] for r in rows], kind, C, seed)

    def table(part):
        X, y, rows = get(data, feature, layer, part)
        t0 = time.perf_counter()
        s = probe(X)
        per_example = (time.perf_counter() - t0) / len(y)  # wall-clock of the dot product
        return score_table(y, s, [r["task"] for r in rows], per_example), rows

    val, _ = table("val")
    out = {}
    for cond in ("test_id", "test_heldout"):
        test, rows = table(cond)
        out[cond] = m = evaluate(val, test, target_fpr)
        m["mean_task_auroc"] = float(np.mean([v["auroc"] for v in m["per_task"].values()]))
        if n_boot:
            m["ci95"] = bootstrap_ci(test, [r["context_key"] for r in rows],
                                     m["threshold"], n_boot, seed)
    return out
