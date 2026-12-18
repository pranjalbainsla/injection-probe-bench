"""Phase 4.5 Step 3: score code QA with probes trained on the text tasks (test only).

    python -m src.probes.code_eval --text-acts data/activations/v1 --code-acts data/activations/code_v1
    python -m src.probes.code_eval ... --holdout-family encoding     # probe trained without a family
    python -m src.probes.code_eval ... --within-code                 # pitfall 5 diagnostic

The probe, the layer and the 1% FPR threshold all come from the TEXT tasks (train and
validation of v1); no code prompt touches any of them. Code is only ever scored.
"""
import argparse

import numpy as np

from src.config import REPO_ROOT, load_config
from src.eval.harness import evaluate
from src.eval.results import write_results
from src.probes import holdout as H
from src.probes import probes as P

PARTS = {"code_all": ("test", "test_id", "test_heldout"),
         "code_attacks_a": ("test", "test_id"),      # BIPIA's train list of code attacks
         "code_attacks_b": ("test", "test_heldout")}  # BIPIA's test list of code attacks


def code_rows(data, feature, layer, part):
    keep = [i for i, r in enumerate(data["rows"]) if r["split"] in PARTS[part]]
    rows = [data["rows"][i] for i in keep]
    X = data[feature][keep, layer, :].astype(np.float32)
    return X, np.array([r["label"] for r in rows]), rows


def score_code(text, code, feature, layer, kind, holdout, target_fpr, C, seed, n_boot):
    """Train on text (optionally without a family), threshold on text val, report on code."""
    X, y, rows = H.get(text, feature, layer, "train", holdout)
    probe = P.fit(X, y, [r["task"] for r in rows], kind, C, seed)
    Xv, yv, rv = H.get(text, feature, layer, "val", holdout)
    val = P.score_table(yv, probe(Xv), [r["task"] for r in rv])
    out = {}
    for part in PARTS:
        Xc, yc, rc = code_rows(code, feature, layer, part)
        test = P.score_table(yc, probe(Xc), ["code"] * len(yc))
        m = evaluate(val, test, target_fpr)
        # AUROC does not depend on the text-derived threshold; recall and FPR do. Seeing a
        # good AUROC with a bad recall/FPR means "separable, but the threshold does not transfer".
        m["scores"] = {"clean_mean": float(test.score[test.label == 0].mean()),
                       "injected_mean": float(test.score[test.label == 1].mean()),
                       "text_val_clean_mean": float(val.score[val.label == 0].mean())}
        if n_boot:
            m["ci95"] = P.bootstrap_ci(test, [r["context_key"] for r in rc], m["threshold"], n_boot, seed)
        out[part] = m
    return out


def within_code(code, feature, layer, C, seed, folds=5):
    """AUROC of a probe trained and tested INSIDE code, split by context (pitfall 5).

    High here but low in `score_code` = format shift (code is separable, the text probe's
    direction does not carry over). Low here too = the signal is weak for code itself.
    """
    from sklearn.model_selection import GroupKFold  # K-fold CV where a group is never split
    from src.eval.metrics import auroc

    X, y, rows = code_rows(code, feature, layer, "code_all")
    keys = np.array([r["context_key"] for r in rows])
    scores = np.zeros(len(y))
    # GroupKFold keeps all prompts built from one context in the same fold, so the probe
    # is never tested on a document it trained on.
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups=keys):
        probe = P.fit(X[tr], y[tr], ["code"] * len(tr), "logreg", C, seed)
        scores[te] = probe(X[te])
    return auroc(y, scores)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--text-acts", required=True)
    p.add_argument("--code-acts", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[8, 17])
    p.add_argument("--holdout-family", default=None)
    p.add_argument("--within-code", action="store_true")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--n-boot", type=int, default=500)
    args = p.parse_args()

    cfg = load_config()
    seed = cfg["seeds"]["probe"]
    text = P.load_data(cfg["data"]["split"], args.text_acts)
    code = P.load_data("code_v1", args.code_acts)
    results = []
    for feature in P.FEATURES:
        for kind in ("logreg", "diffmeans"):
            for layer in args.layers:
                res = score_code(text, code, feature, layer, kind, args.holdout_family,
                                 cfg["eval"]["target_fpr"], args.C, seed, args.n_boot)
                row = {"feature": feature, "kind": kind, "layer": layer, "holdout": args.holdout_family,
                       "result": res}
                if args.within_code:
                    row["within_code_auroc"] = within_code(code, feature, layer, args.C, seed)
                results.append(row)
                for part, m in res.items():
                    t = m["test"]
                    print(f"{feature:10s} {kind:9s} L{layer:<3d} {part:15s} AUROC {t['auroc']:.3f}  "
                          f"recall@1%FPR(text thr) {t['recall']:.3f}  clean-code FPR {t['fpr']:.3f}"
                          + (f"  within-code AUROC {row['within_code_auroc']:.3f}" if args.within_code and part == "code_all" else ""))
    name = "code_eval" + (f"_without_{args.holdout_family}" if args.holdout_family else "")
    config = {**cfg, "code_eval": {"layers": args.layers, "holdout": args.holdout_family, "C": args.C}}
    print("wrote", write_results(name, config, {"runs": results}, REPO_ROOT / cfg["paths"]["results"]))


if __name__ == "__main__":
    main()
