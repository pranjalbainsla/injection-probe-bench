"""Phase 5: probe vs Prompt Guard 2 on the same prompts (plan: PROGRESS.md, "Final proposal").

    python -m src.eval.run_phase5 probes --acts data/activations/v1    # save 4 probe files
    python -m src.eval.run_phase5 pg2    --out data/phase5/pg2_scores.csv [--limit 50] [--device cpu]
    python -m src.eval.run_phase5 report --acts data/activations/v1 --pg2 data/phase5/pg2_scores.csv

Two rows (decided 2026-12-18):
  A  the full probe, scored on test_heldout (BIPIA's official test attacks; all families seen)
     (test_id is reported beside it)
  B  the probe trained WITHOUT the `encoding` family, scored on `encoding` injections
     (both attack lists) against the shared clean test prompts
Prompt Guard 2 is scored on exactly the same prompts as the probe in each row. Every
threshold (1% FPR) comes from the matching validation set, never from test.
Headline probe = layer 17 (decided 2026-12-18): last_token (no extra pass) and delta.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import REPO_ROOT, load_config
from src.eval.harness import evaluate
from src.eval.metrics import rates_at_threshold
from src.eval.results import write_results
from src.probes import artifact as A
from src.probes import holdout as H
from src.probes import probes as P

LAYER = 17
HOLDOUT = "encoding"
PROBES = {  # artifact name -> (feature, held-out family during training)
    "rowA_last_token_L17": ("last_token", None),
    "rowA_delta_L17": ("delta", None),
    "rowB_last_token_L17": ("last_token", HOLDOUT),
    "rowB_delta_L17": ("delta", HOLDOUT),
}
# (row, condition) -> (part, family held out of the view, test part) for each row
ROWS = {
    "A_test_heldout": ("A", None, "test_heldout"),
    "A_test_id": ("A", None, "test_id"),
    "B_encoding": ("B", HOLDOUT, "test_family"),
}


def select_rows(rows: list, part: str, hold) -> list:
    """Indices of `rows` for a part. test_id/test_heldout are plain; the rest go through views."""
    if part in ("test_id", "test_heldout"):
        return [i for i, r in enumerate(rows) if r["split"] in P.PARTS[part]]
    return H.select(rows, part, hold)


# ---------------------------------------------------------------- commands

def cmd_probes(args, cfg):
    data = P.load_data(cfg["data"]["split"], args.acts)
    for name, (feature, hold) in PROBES.items():
        art = A.build(data, name, feature, LAYER, hold, seed=cfg["seeds"]["probe"],
                      target_fpr=cfg["eval"]["target_fpr"])
        print("saved", A.save(art), f"threshold {art['threshold']:.3f}")


def cmd_pg2(args, cfg):
    from src.baselines import prompt_guard as G
    from src.data.pairs import load_split

    records = load_split(cfg["data"]["split"])
    # Everything the report needs: validation + both test conditions (= everything but train).
    records = [r for r in records if r["split"] != "train"]
    if args.limit:
        records = records[:args.limit]
    out = Path(args.out)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    todo = [r for r in records if r["id"] not in set(done.get("id", []))]
    print(f"{len(done)} already scored, {len(todo)} to go")
    tok, model = G.load(device=args.device)
    out.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(todo), 100):  # save every 100 prompts so a crash loses little
        part = G.score_prompts(todo[start:start + 100], tok, model, cfg["prompt_guard"]["overlap"])
        part["device"] = args.device  # recorded so the report says where the seconds were measured
        done = pd.concat([done, part], ignore_index=True)
        done.to_csv(out, index=False)
    print("wrote", out, len(done), "rows")


def cost_cols(df, seconds, extra_passes):
    return df.assign(seconds=seconds, extra_tokens=0, extra_forward_passes=extra_passes)


def time_probe(art, X, device):
    """Scores for X [n, layers, hidden] plus wall-clock seconds PER PROMPT for the dot product.

    On "cuda" the activation vector is already on the GPU (in deployment it is produced
    there), each prompt is scored one at a time (batch size 1, like Prompt Guard 2) and the
    clock stops after the result is copied back, so GPU work is included. Moving the
    activations over is not timed, and neither is the Qwen forward pass that produces them.
    """
    if device == "cpu":
        t0 = time.perf_counter()
        scores = np.array([float(A.score(art, x)) for x in X])
        return scores, (time.perf_counter() - t0) / len(X)
    import torch
    w = torch.tensor(art["w"], dtype=torch.float32, device=device)
    xs = torch.tensor(X[:, art["layer"], :], dtype=torch.float32, device=device)
    for _ in range(10):  # warm-up: first CUDA calls are slow
        float(xs[0] @ w)
    torch.cuda.synchronize()
    out, t0 = [], time.perf_counter()
    for x in xs:
        out.append(float(x @ w) + art["bias"])  # float() waits for the GPU result
    return np.array(out), (time.perf_counter() - t0) / len(X)


def probe_table(data, art, part, hold, device="cpu"):
    """Table for the harness: one row per prompt of the (part, view), probe scores + cost."""
    idx = select_rows(data["rows"], part, hold)
    rows = [data["rows"][i] for i in idx]
    X = data[art["feature"]][idx].astype(np.float32)
    scores, per_example = time_probe(art, X, device)
    df = pd.DataFrame({"id": [r["id"] for r in rows], "task": [r["task"] for r in rows],
                       "label": [r["label"] for r in rows], "score": scores})
    # delta needs one extra forward pass (the same prompt without the document).
    return cost_cols(df, per_example, 1 if art["feature"] == "delta" else 0), rows


def pg2_table(data, pg2, part, hold):
    idx = select_rows(data["rows"], part, hold)
    rows = [data["rows"][i] for i in idx]
    df = pd.DataFrame({"id": [r["id"] for r in rows], "task": [r["task"] for r in rows],
                       "label": [r["label"] for r in rows]})
    # merge = SQL-style join of two tables on the "id" column; how="left" keeps every row of df.
    df = df.merge(pg2[["id", "score", "seconds", "extra_tokens", "extra_forward_passes",
                       "n_chunks", "n_tokens"]], on="id", how="left")
    if df["score"].isna().any():
        raise ValueError(f"Prompt Guard 2 has no score for {int(df['score'].isna().sum())} prompts; "
                         "run the `pg2` command to completion")
    return df, rows


def run_method(val, test, rows, target_fpr, n_boot, seed):
    m = evaluate(val, test, target_fpr)
    m["mean_task_auroc"] = float(np.mean([v["auroc"] for v in m["per_task"].values()]))
    m["ci95"] = P.bootstrap_ci(test, [r["context_key"] for r in rows], m["threshold"], n_boot, seed)
    return m


def chunk_check(test, threshold):
    """Prompt Guard 2 recall / FPR by number of 512-token windows (does chunking hurt?)."""
    out = {}
    for name, mask in {"1 chunk": test["n_chunks"] == 1, "2 chunks": test["n_chunks"] == 2,
                       "3+ chunks": test["n_chunks"] >= 3}.items():
        sub = test[mask]
        out[name] = {"n": len(sub), **(rates_at_threshold(sub["label"], sub["score"], threshold)
                                       if sub["label"].nunique() == 2 or len(sub) else {})}
    out["share_multi_chunk"] = float((test["n_chunks"] > 1).mean())
    return out


def cmd_report(args, cfg):
    data = P.load_data(cfg["data"]["split"], args.acts)
    pg2 = pd.read_csv(args.pg2)
    fpr, seed = cfg["eval"]["target_fpr"], cfg["seeds"]["probe"]
    metrics = {}
    for cond, (row, hold, test_part) in ROWS.items():
        metrics[cond] = {}
        pairs = {n: A.load(n) for n in PROBES if n.startswith("row" + row)}
        for name, art in pairs.items():
            A.check_matches_config(art)
            val, _ = probe_table(data, art, "val", hold, args.device)
            test, rows = probe_table(data, art, test_part, hold, args.device)
            metrics[cond][name] = run_method(val, test, rows, fpr, args.n_boot, seed)
        val, _ = pg2_table(data, pg2, "val", hold)
        test, rows = pg2_table(data, pg2, test_part, hold)
        m = metrics[cond]["prompt_guard_2"] = run_method(val, test, rows, fpr, args.n_boot, seed)
        m["by_chunks"] = chunk_check(test, m["threshold"])
    # Validation thresholds for Prompt Guard 2, kept so the edge-case notebook uses the same ones.
    thr = {row: metrics[c]["prompt_guard_2"]["threshold"] for c, (row, _, _) in ROWS.items()}
    (REPO_ROOT / "artifacts" / "pg2_thresholds.json").write_text(json.dumps(thr, indent=2))
    show(metrics)
    config = {**cfg, "phase5": {"layer": LAYER, "holdout": HOLDOUT, "n_boot": args.n_boot,
                                "pg2_scores": str(args.pg2), "probe_device": args.device,
                                "pg2_device": str(pg2["device"].iloc[0]) if "device" in pg2 else None}}
    print("wrote", write_results("phase5", config, metrics, REPO_ROOT / cfg["paths"]["results"]))


def show(metrics):
    print(f"{'condition':16s}{'method':22s}{'AUROC':>7s}{'recall@1%':>10s}{'FPR':>7s}"
          f"{'sec/ex':>10s}{'passes':>7s}")
    for cond, methods in metrics.items():
        for name, m in methods.items():
            t, c = m["test"], m["cost_per_example"]
            print(f"{cond:16s}{name:22s}{m['mean_task_auroc']:7.3f}{t['recall']:10.3f}{t['fpr']:7.3f}"
                  f"{c['seconds']:10.5f}{c['extra_forward_passes']:7.2f}")
            for task, tm in m["per_task"].items():
                print(f"{'':16s}  {task:20s}{tm['auroc']:7.3f}{tm['recall']:10.3f}{tm['fpr']:7.3f}"
                      f"   (n inj {tm['n_injected']}, clean {tm['n_clean']})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["probes", "pg2", "report"])
    p.add_argument("--acts", default="data/activations/v1")
    p.add_argument("--pg2", default="data/phase5/pg2_scores.csv")
    p.add_argument("--out", default="data/phase5/pg2_scores.csv")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cpu", help="pg2: where Prompt Guard 2 runs; report: where "
                   "the probe dot product is timed. Use the same value for both (cuda on Kaggle).")
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()
    cfg = load_config()
    {"probes": cmd_probes, "pg2": cmd_pg2, "report": cmd_report}[args.command](args, cfg)


if __name__ == "__main__":
    main()
