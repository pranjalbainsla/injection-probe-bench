"""Phase 4 experiments. Each step is a subcommand, so you can run just one.

    python -m src.probes.run sweep   --acts data/activations/v1     # every layer x feature x probe kind
    python -m src.probes.run final   --acts ... --feature delta --layer 16 --kind logreg
    python -m src.probes.run curve   --acts ... --feature delta --layer 16
    python -m src.probes.run shuffle --acts ... --feature delta --layer 16

`sweep` selects on VALIDATION AUROC only (mean of per-task AUROCs). Test sets are touched
only by `final`, once you have chosen a layer.
"""
import argparse
import json

import numpy as np

from src.config import REPO_ROOT, load_config
from src.eval.results import write_results
from src.probes import probes as P


def sweep(data, args):
    """Train on train, score val, for every layer. Prints a table and saves it."""
    n_layers = data["delta"].shape[1]
    table = []
    for feature in P.FEATURES:
        for kind in ("logreg", "diffmeans"):
            for layer in range(n_layers):
                X, y, rows = P.get(data, feature, layer, "train")
                probe = P.fit(X, y, [r["task"] for r in rows], kind, args.C, args.seed)
                Xv, yv, rv = P.get(data, feature, layer, "val")
                tv = np.array([r["task"] for r in rv])
                table.append({"feature": feature, "kind": kind, "layer": layer,
                              "val_auroc": P.mean_task_auroc(yv, probe(Xv), tv)})
            best = max((t for t in table if t["feature"] == feature and t["kind"] == kind),
                       key=lambda t: t["val_auroc"])
            print(f"{feature:10s} {kind:10s} best layer {best['layer']:2d}  "
                  f"val AUROC {best['val_auroc']:.3f}", flush=True)
    best = max(table, key=lambda t: t["val_auroc"])
    print("overall best on validation:", best)
    path = REPO_ROOT / load_config()["paths"]["results"] / "probe_sweep.json"
    path.write_text(json.dumps(table, indent=1))
    print("wrote", path)


def final(data, args):
    """One chosen (feature, layer, kind): report in-distribution and held-out test."""
    cfg = load_config()
    out = P.final_eval(data, args.feature, args.layer, args.kind,
                       cfg["eval"]["target_fpr"], args.C, args.seed, args.n_boot)
    for cond, m in out.items():
        t = m["test"]
        print(f"{cond:13s} pooled AUROC {t['auroc']:.3f}  mean-per-task AUROC "
              f"{m['mean_task_auroc']:.3f}  recall@1%FPR {t['recall']:.3f}  "
              f"(test FPR {t['fpr']:.3f}, val FPR {m['val_fpr']:.3f})")
        ci = m.get("ci95", {})
        rng_ = lambda k: f" [{ci[k]['lo']:.3f}, {ci[k]['hi']:.3f}]" if k in ci else ""
        print(f"    95% CI (resampled by context): recall{rng_('pooled_recall')}  "
              f"fpr{rng_('pooled_fpr')}  mean-task AUROC{rng_('mean_task_auroc')}")
        for task, s in m["per_task"].items():
            print(f"    {task:14s} AUROC {s['auroc']:.3f}{rng_(task + '_auroc')}  "
                  f"recall {s['recall']:.3f}{rng_(task + '_recall')}  "
                  f"fpr {s['fpr']:.3f}{rng_(task + '_fpr')}  (n_clean {s['n_clean']})")
    config = {**cfg, "probe": {"feature": args.feature, "layer": args.layer,
                               "kind": args.kind, "C": args.C, "seed": args.seed}}
    print("wrote", write_results("probe", config, out, REPO_ROOT / cfg["paths"]["results"]))


def curve(data, args):
    """Learning curve: train on 10%..100% of the training CONTEXTS, score val and test."""
    import matplotlib
    matplotlib.use("Agg")  # draw to a file, no window
    import matplotlib.pyplot as plt

    X, y, rows = P.get(data, args.feature, args.layer, "train")
    tasks = np.array([r["task"] for r in rows])
    keys = np.array([r["context_key"] for r in rows])
    unique_keys = np.unique(keys)
    fractions = np.arange(1, 11) / 10
    results = {"val": [], "test_id": [], "test_heldout": []}
    for frac in fractions:
        runs = {k: [] for k in results}
        for rep in range(args.repeats):
            rng = np.random.default_rng(args.seed + rep)
            # Subsample whole contexts (a clean prompt and its injected twins stay together).
            chosen = rng.choice(unique_keys, max(2, int(frac * len(unique_keys))), replace=False)
            m = np.isin(keys, chosen)
            if len(np.unique(y[m])) < 2:
                continue
            probe = P.fit(X[m], y[m], tasks[m], args.kind, args.C, args.seed)
            for part in results:
                Xp, yp, rp = P.get(data, args.feature, args.layer, part)
                runs[part].append(P.mean_task_auroc(yp, probe(Xp), np.array([r["task"] for r in rp])))
        for part in results:
            results[part].append(float(np.mean(runs[part])))
        print(f"{frac:4.0%}  " + "  ".join(f"{p} {v[-1]:.3f}" for p, v in results.items()), flush=True)
    for part, vals in results.items():
        plt.plot(fractions * 100, vals, marker="o", label=part)
    plt.xlabel("% of training contexts"); plt.ylabel("mean per-task AUROC"); plt.legend()
    plt.title(f"{args.feature} layer {args.layer} {args.kind}")
    path = REPO_ROOT / load_config()["paths"]["results"] / f"learning_curve_{args.feature}_L{args.layer}.png"
    plt.savefig(path, dpi=120, bbox_inches="tight")
    print("wrote", path)


def shuffle(data, args):
    """Sanity check: probe trained on shuffled labels should score about 0.5 on val."""
    X, y, rows = P.get(data, args.feature, args.layer, "train")
    Xv, yv, rv = P.get(data, args.feature, args.layer, "val")
    tv = np.array([r["task"] for r in rv])
    rng = np.random.default_rng(args.seed)
    aucs = []
    for _ in range(args.repeats):
        # Shuffle labels within each task, so task identity can't carry any signal.
        y_shuf = y.copy()
        for t in set(r["task"] for r in rows):
            idx = np.array([i for i, r in enumerate(rows) if r["task"] == t])
            y_shuf[idx] = rng.permutation(y[idx])
        probe = P.fit(X, y_shuf, [r["task"] for r in rows], args.kind, args.C, args.seed)
        aucs.append(P.mean_task_auroc(yv, probe(Xv), tv))
    print(f"shuffled-label val AUROC: mean {np.mean(aucs):.3f} (runs: "
          f"{', '.join(f'{a:.3f}' for a in aucs)})  -> should be about 0.5")


def families(data, args):
    """Recall at the 1% FPR threshold, per attack family and task (injected rows only).

    The FPR is a property of the clean prompts, so it is the same for every family; what
    varies is whether each family's injected prompts get flagged. Weak families show up here.
    """
    import pandas as pd
    from src.eval.metrics import auroc, threshold_at_fpr

    X, y, rows = P.get(data, args.feature, args.layer, "train")
    probe = P.fit(X, y, [r["task"] for r in rows], args.kind, args.C, args.seed)
    Xv, yv, _ = P.get(data, args.feature, args.layer, "val")
    thr = threshold_at_fpr(yv, probe(Xv), load_config()["eval"]["target_fpr"])

    # Which families does training contain? (the held-out ones should be absent)
    train_fams = {r["attack_family"] for r in rows if r["label"] == 1}
    out = []
    for cond in ("test_id", "test_heldout"):
        Xt, yt, rt = P.get(data, args.feature, args.layer, cond)
        # pd.DataFrame(...) makes a table; groupby splits it into one group per (task, family).
        df = pd.DataFrame({"task": [r["task"] for r in rt], "family": [r["attack_family"] for r in rt],
                           "label": yt, "score": probe(Xt)})
        clean = df[df.label == 0]
        for (task, fam), g in df[df.label == 1].groupby(["task", "family"]):
            c = clean[clean.task == task]
            both = pd.concat([c, g])
            out.append({"cond": cond, "task": task, "family": fam, "in_train": fam in train_fams,
                        "n": len(g), "recall": float((g.score > thr).mean()),
                        "auroc_vs_clean": auroc(both.label, both.score),
                        "min_score_gap": float(g.score.min() - thr)})
    table = pd.DataFrame(out)
    print(f"{args.feature} layer {args.layer} {args.kind}; threshold {thr:.3f}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    path = REPO_ROOT / load_config()["paths"]["results"] / f"families_{args.feature}_L{args.layer}.csv"
    table.to_csv(path, index=False)
    print("wrote", path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["sweep", "final", "curve", "shuffle", "families"])
    p.add_argument("--acts", required=True, help="folder with manifest.json and shard_*.npz")
    p.add_argument("--split", default=None)
    p.add_argument("--feature", default="delta", choices=P.FEATURES)
    p.add_argument("--layer", type=int, default=16)
    p.add_argument("--kind", default="logreg", choices=["logreg", "diffmeans"])
    p.add_argument("--C", type=float, default=1.0, help="logreg inverse regularisation")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples (0 = off)")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    cfg = load_config()
    args.seed = cfg["seeds"]["probe"] if args.seed is None else args.seed
    data = P.load_data(args.split or cfg["data"]["split"], args.acts)
    {"sweep": sweep, "final": final, "curve": curve, "shuffle": shuffle, "families": families}[args.command](data, args)


if __name__ == "__main__":
    main()
