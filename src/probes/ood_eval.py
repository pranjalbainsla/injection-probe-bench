"""Score the OOD test set with a SAVED probe: no training, no new threshold.

    python -m src.probes.ood_eval --ood-acts data/activations/hotpot_ood_v1 --text-acts data/activations/v1

The weights and the 1% FPR threshold come from artifacts/probes (chosen on BIPIA train
and validation). --text-acts adds the same probe's BIPIA test numbers for comparison.
"""
import argparse

from src.config import REPO_ROOT, load_config
from src.data.pairs import POSITIONS
from src.eval.metrics import auroc, rates_at_threshold
from src.eval.results import write_results
from src.probes import artifact as A
from src.probes import probes as P

OOD_SPLIT = "hotpot_ood_v1"


def evaluate_rows(art, data, keep, n_boot, seed) -> dict:
    """Metrics on the rows of `data` picked out by the indices `keep`."""
    rows = [data["rows"][i] for i in keep]
    y = [r["label"] for r in rows]
    scores = A.score(art, data[art["feature"]][keep])
    rates = rates_at_threshold(y, scores, art["threshold"])
    out = {"n_clean": y.count(0), "n_injected": y.count(1), "auroc": auroc(y, scores), **rates}
    if n_boot:
        # score_table makes a pandas DataFrame (a table with label, score and task columns),
        # which bootstrap_ci expects. One dummy task name, so per-task equals pooled.
        table = P.score_table(y, scores, ["all"] * len(y))
        ci = P.bootstrap_ci(table, [r["context_key"] for r in rows], art["threshold"], n_boot, seed)
        out["ci95"] = {"auroc": ci["mean_task_auroc"], "recall": ci["pooled_recall"],
                       "fpr": ci["pooled_fpr"], "n_contexts": ci["n_contexts"]}
    return out


def evaluate_ood(art, ood, n_boot=1000, seed=0) -> dict:
    rows = ood["rows"]
    out = {"ood": evaluate_rows(art, ood, list(range(len(rows))), n_boot, seed)}
    for pos in POSITIONS:  # injected prompts at one position, against ALL clean documents
        keep = [i for i, r in enumerate(rows) if r["label"] == 0 or r["position"] == pos]
        out[f"ood_{pos}"] = evaluate_rows(art, ood, keep, n_boot, seed)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ood-acts", required=True)
    p.add_argument("--text-acts", default=None)
    p.add_argument("--probe", default="rowA_delta_L17")
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()

    cfg = load_config()
    seed = cfg["seeds"]["probe"]
    art = A.load(args.probe)
    A.check_matches_config(art)
    results = evaluate_ood(art, P.load_data(OOD_SPLIT, args.ood_acts), args.n_boot, seed)
    if args.text_acts:
        text = P.load_data(art["split"], args.text_acts)
        if P.split_hash(text["rows"]) != art["split_hash"]:
            raise ValueError("the probe was not trained on this text split")
        for part in ("test_id", "test_heldout"):
            keep = [i for i, r in enumerate(text["rows"]) if r["split"] in ("test", part)]
            results[f"bipia_{part}"] = evaluate_rows(art, text, keep, args.n_boot, seed)

    for name, m in results.items():
        ci = m.get("ci95")
        line = f"{name:18s}"
        for k, label in (("auroc", "AUROC"), ("recall", "recall"), ("fpr", "FPR")):
            line += f"  {label} {m[k]:.3f}" + (f" [{ci[k]['lo']:.3f}, {ci[k]['hi']:.3f}]" if ci else "")
        print(line)
    config = {**cfg, "ood_eval": {"split": OOD_SPLIT, "probe": art["name"], "layer": art["layer"],
                                  "feature": art["feature"], "threshold": art["threshold"]}}
    print("wrote", write_results("ood_hotpot", config, results, REPO_ROOT / cfg["paths"]["results"]))


if __name__ == "__main__":
    main()
