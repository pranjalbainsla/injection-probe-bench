"""Save a trained logistic-regression probe as one small JSON file, and score with it.

A probe is `score = x @ w + b` on the layer-L activation x, flagged when score > threshold.
The threshold is the 1% FPR threshold chosen on VALIDATION (never on test or edge cases).
The file holds everything needed (weights, layer, feature, threshold, what it was trained
on), so the edge-case notebook never needs the 1 GB activation cache.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from src.config import REPO_ROOT, load_config
from src.eval.metrics import threshold_at_fpr
from src.extract import prompt as qwen_prompt
from src.probes import holdout as H
from src.probes import probes as P

ARTIFACT_DIR = REPO_ROOT / "artifacts" / "probes"


def prompt_hash() -> str:
    """Hash of the prompt template text (no tokenizer needed)."""
    return hashlib.sha256("\x00".join([qwen_prompt.SYSTEM, qwen_prompt.USER]).encode()).hexdigest()


def build(data, name, feature, layer, holdout=None, C=1.0, seed=0, target_fpr=0.01) -> dict:
    """Train on `train` (minus `holdout` family's injections), threshold on the matching `val`."""
    X, y, rows = H.get(data, feature, layer, "train", holdout)
    probe = P.fit(X, y, [r["task"] for r in rows], "logreg", C, seed)
    Xv, yv, _ = H.get(data, feature, layer, "val", holdout)
    cfg = load_config()
    return {
        "name": name, "feature": feature, "layer": layer, "holdout_family": holdout,
        "C": C, "seed": seed, "target_fpr": target_fpr,
        "threshold": threshold_at_fpr(yv, probe(Xv), target_fpr),
        "bias": probe.linear["b"], "weights": probe.linear["w"].astype(float).tolist(),
        "model": cfg["model"]["name"], "revision": cfg["model"]["revision"],
        "dtype": cfg["model"]["dtype"], "prompt_hash": prompt_hash(),
        "split": cfg["data"]["split"], "split_hash": P.split_hash(data["rows"]),
    }


def save(art: dict, out_dir=ARTIFACT_DIR) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{art['name']}.json"
    path.write_text(json.dumps(art))
    return path


def load(name_or_path, out_dir=ARTIFACT_DIR) -> dict:
    path = Path(name_or_path)
    if not path.exists():
        path = Path(out_dir) / f"{name_or_path}.json"
    art = json.loads(path.read_text())
    art["w"] = np.asarray(art["weights"], dtype=np.float64)
    return art


def check_matches_config(art: dict) -> None:
    """Refuse an artifact made with another model, dtype or prompt template."""
    cfg = load_config()
    want = {"model": cfg["model"]["name"], "revision": cfg["model"]["revision"],
            "dtype": cfg["model"]["dtype"], "prompt_hash": prompt_hash()}
    bad = [k for k, v in want.items() if art.get(k) != v]
    if bad:
        raise ValueError(f"probe {art['name']} does not match the config on: {bad}")


def score(art: dict, activations: np.ndarray) -> np.ndarray:
    """Scores for activations [n, layers, hidden] or one prompt [layers, hidden]."""
    x = np.asarray(activations, dtype=np.float64)
    return x[..., art["layer"], :] @ art["w"] + art["bias"]


def flag(art: dict, scores) -> np.ndarray:
    return np.asarray(scores) > art["threshold"]
