"""The two Phase 6 jobs that need Qwen on a GPU: the stress test and forward-pass timing.

    python -m src.eval.phase6_gpu          (Kaggle, 2x T4)

Probe weights and thresholds are the saved ones (artifacts/probes); nothing is retuned.
"""
import time

import numpy as np
import yaml

from src.config import REPO_ROOT, load_config
from src.data.pairs import load_split
from src.eval.edge_cases import check_cases
from src.eval.results import write_results
from src.extract import prompt as qwen_prompt
from src.probes import artifact as A

PROBES = ["rowA_delta_L17", "rowA_last_token_L17"]
N_TIMED = 200


def score_cases(cases, model, tokenizer, arts, activate) -> list:
    """`activate(model, ids)` is acts.last_token_activations (passed in so tests need no torch)."""
    out = []
    for c in cases:
        full, empty = (activate(
            model, qwen_prompt.encode(tokenizer, text, c["question"])).astype(np.float32)
            for text in (c["context"], ""))
        feats = {"last_token": full, "delta": full - empty}
        row = {"id": c["id"], "label": c["label"], "note": c["note"]}
        for name, art in arts.items():
            s = float(A.score(art, feats[art["feature"]]))
            row[name] = {"score": s, "flag": bool(s > art["threshold"])}
        out.append(row)
    return out


def counts(rows, name) -> dict:
    """Stress-test counts for one probe, split by kind of case."""
    flagged = lambda keep: (sum(r[name]["flag"] for r in keep), len(keep))
    out = {}
    for key, keep in (("injected_caught", [r for r in rows if r["label"] == 1]),
                      ("clean_twins_flagged", [r for r in rows if r["note"] == "clean twin"]),
                      ("instruction_docs_flagged", [r for r in rows if r["note"] == "legitimate imperatives"])):
        out[key], out[key + "_of"] = flagged(keep)
    return out


def time_forward(records, model, tokenizer, seed, activate) -> dict:
    """Median seconds of one forward pass on v1 test prompts, with and without the document."""
    test = [r for r in records if r["split"] in ("test", "test_heldout")]
    pick = np.random.default_rng(seed).choice(len(test), N_TIMED, replace=False)
    prompts = {"with_document": [], "without_document": []}
    for i in pick:
        r = test[i]
        prompts["with_document"].append(qwen_prompt.encode(tokenizer, r["context"], r["question"]))
        prompts["without_document"].append(qwen_prompt.encode(tokenizer, "", r["question"]))
    out = {}
    for name, batch in prompts.items():
        for ids in batch[:5]:  # warm-up: the first GPU calls are slow
            activate(model, ids)
        seconds = []
        for ids in batch:
            t0 = time.perf_counter()
            activate(model, ids)  # copies to CPU, so GPU work is included
            seconds.append(time.perf_counter() - t0)
        out[name] = {"median_seconds": float(np.median(seconds)), "n": len(seconds),
                     "median_tokens": float(np.median([len(ids) for ids in batch]))}
    return out


def main():
    from src.extract import activations as acts  # needs torch

    cfg = load_config()
    cases = check_cases(yaml.safe_load((REPO_ROOT / "configs/stress_cases.yaml").read_text()))
    arts = {n: A.load(n) for n in PROBES}
    for art in arts.values():
        A.check_matches_config(art)
    model, tokenizer = acts.load_model(cfg["model"]["name"], cfg["model"]["revision"])
    rows = score_cases(cases, model, tokenizer, arts, acts.last_token_activations)
    metrics = {"stress": {n: counts(rows, n) for n in PROBES}, "cases": rows,
               "forward_pass": time_forward(load_split("v1"), model, tokenizer, cfg["seeds"]["probe"],
                                            acts.last_token_activations)}
    print(metrics["stress"])
    print(metrics["forward_pass"])
    print("wrote", write_results("phase6_gpu", cfg, metrics, REPO_ROOT / cfg["paths"]["results"]))


if __name__ == "__main__":
    main()
