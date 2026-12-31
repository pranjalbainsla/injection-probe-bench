"""Compute the intervention directions from the cached v1 DELTA activations (run on your laptop).

    python -m src.intervene.directions --acts data/activations/v1

Writes artifacts/intervention_directions_v1.npz, which is small enough to commit, so the
Kaggle notebook does not need the activation cache. Uses TRAIN rows only.

Per direction kind and layer:
    {kind}_d        unit vector pointing from clean towards injected  [layers, hidden]
    {kind}_gap      mean(injected . d) - mean(clean . d)              [layers]
    {kind}_mu_{task} mean(clean delta . d) for that task (benign mean) [layers]

delta = h(prompt) - h(same prompt, empty document), at the last prompt token.
"""
import argparse

import numpy as np

from src.config import REPO_ROOT, load_config
from src.probes import probes as P

OUT = REPO_ROOT / "artifacts" / "intervention_directions_v1.npz"


def compute(X: np.ndarray, y: np.ndarray, tasks: np.ndarray, kinds=("diffmeans", "logreg"),
            C=1.0, seed=0) -> dict:
    """X: [n, layers, hidden]. Tasks count equally, however many rows each has."""
    names = np.unique(tasks)
    out = {}
    for kind in kinds:
        ds, gaps, mus = [], [], {t: [] for t in names}
        for layer in range(X.shape[1]):
            Xl = X[:, layer, :].astype(np.float32)
            if kind == "diffmeans":
                d = np.mean([Xl[(tasks == t) & (y == 1)].mean(0) - Xl[(tasks == t) & (y == 0)].mean(0)
                             for t in names], axis=0)
            else:  # the probe's own weight vector (scikit-learn logistic regression, see probes.fit)
                d = P.fit(Xl, y, tasks, "logreg", C, seed).linear["w"]
            d = (d / np.linalg.norm(d)).astype(np.float32)
            proj = Xl @ d  # one number per prompt: how far it sits along d
            ds.append(d)
            gaps.append(np.mean([proj[(tasks == t) & (y == 1)].mean()
                                 - proj[(tasks == t) & (y == 0)].mean() for t in names]))
            for t in names:
                mus[t].append(proj[(tasks == t) & (y == 0)].mean())
        out[f"{kind}_d"] = np.stack(ds)
        out[f"{kind}_gap"] = np.array(gaps, dtype=np.float32)
        for t in names:
            out[f"{kind}_mu_{t}"] = np.array(mus[t], dtype=np.float32)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", default=str(REPO_ROOT / "data" / "activations" / "v1"))
    args = p.parse_args()
    cfg = load_config()
    data = P.load_data("v1", args.acts)  # refuses a cache from another model or split
    idx = [i for i, r in enumerate(data["rows"]) if r["split"] == "train"]
    rows = [data["rows"][i] for i in idx]
    out = compute(data["delta"][idx], np.array([r["label"] for r in rows]),
                  np.array([r["task"] for r in rows]), seed=cfg["seeds"]["probe"])
    out["model"] = np.array(cfg["model"]["name"])
    out["revision"] = np.array(cfg["model"]["revision"])
    OUT.parent.mkdir(exist_ok=True)
    out["feature"] = np.array("delta")
    np.savez_compressed(OUT, **out)
    print("wrote", OUT)
    for k in ("diffmeans_gap", "logreg_gap"):
        print(k, np.round(out[k], 1).tolist())


if __name__ == "__main__":
    main()
