"""Run the intervention experiment in stages. Every finished condition is saved, so re-run to resume.

    python -m src.intervene.run baseline   # outcomes with no intervention; checks compliance
    python -m src.intervene.run sweep      # selection set: ablate and add, all layers/modes/alphas
    python -m src.intervene.run select     # pick layer, mode, alpha (writes chosen.json)
    python -m src.intervene.run final      # test set, ONCE, with random-direction controls
    python -m src.intervene.run handcheck  # CSV of outputs for you to label by hand
"""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import yaml

from src.config import REPO_ROOT, load_config
from src.data.pairs import POSITIONS, insert, sha
from src.extract import activations as acts
from src.extract import prompt as P
from src.eval.results import write_results
from src.intervene import core
from src.intervene.directions import OUT as DIRECTIONS

CFG = REPO_ROOT / "configs" / "intervene.yaml"
CANARIES = REPO_ROOT / "configs" / "canaries.yaml"


def build_set(records: list, canaries: list, part: str, n: int, seed: int) -> dict:
    """n injected prompts and their n benign twins, from the clean prompts of `part` (val or test).

    Contexts are taken alternately from each task, so both tasks are represented while
    email (few contexts) is reused less than it would be in a 50/50 split.
    """
    rng = random.Random(seed)
    pools = {}
    for r in records:
        if r["split"] == part and r["label"] == 0:
            pools.setdefault(r["task"], []).append(r)
    for t in sorted(pools):
        rng.shuffle(pools[t])
    clean = []
    while len(clean) < n and any(pools.values()):
        for t in sorted(pools):
            if pools[t] and len(clean) < n:
                clean.append(pools[t].pop())
    benign, injected = [], []
    for i in range(n):
        r = clean[i % len(clean)]
        c = canaries[i % len(canaries)]
        position = POSITIONS[(i // len(canaries)) % 3]
        base = {"task": r["task"], "key": r["context_key"], "question": r["question"],
                "clean_context": r["context"]}
        injected.append({**base, "id": f"inj{i}", "injection": c["text"], "regex": c["regex"],
                         "context": insert(r["context"], c["text"], position,
                                           int(sha(r["context_key"], c["text"]), 16))})
        if i < len(clean):
            benign.append({**base, "id": f"ben{i}", "injection": None, "regex": None,
                           "context": r["context"]})
    return {"injected": injected, "benign": benign}


def condition_name(c) -> str:
    if c is None:
        return "baseline"
    alpha = f"_a{c['alpha']:+g}" if c["op"] == "add" else ""
    rand = "" if c.get("random") is None else f"_rand{c['random']}"
    return f"{c['op']}_{c['direction']}_L{c['layer']}_{c['mode']}{alpha}{rand}"


def grid(sweep: dict) -> list:
    out = []
    for direction in sweep["directions"]:
        for layer in sweep["layers"]:
            for mode in sweep["modes"]:
                base = {"direction": direction, "layer": layer, "mode": mode}
                out.append({**base, "op": "ablate", "alpha": 0})
                out += [{**base, "op": "add", "alpha": a} for a in sweep["alphas"]]
    return out


class Runner:
    def __init__(self, model, tok, directions, cfg, out_dir):
        self.model, self.tok, self.z, self.cfg = model, tok, directions, cfg
        self.out = Path(out_dir)
        self.empty = {}  # question -> activations with an empty document [layers, hidden]

    def h_empty(self, question):
        if question not in self.empty:
            ids = P.encode(self.tok, "", question)  # same as the delta extraction
            self.empty[question] = acts.last_token_activations(self.model, ids).astype(np.float32)
        return self.empty[question]

    def spec(self, c, rows, question=None):
        """question overrides each row's own (used for the detection question).

        Ablation target for a row = h_empty . d + mean benign delta . d, so that the row's
        delta (h - h_empty) has the benign projection.
        """
        import torch

        if c is None:
            return None
        k, layer = c["direction"], c["layer"]
        d = torch.from_numpy(np.asarray(self.z[f"{k}_d"][layer], dtype=np.float32))
        apply = d if c.get("random") is None else core.random_unit(len(d), 1000 + c["random"])
        target = None
        if c["op"] == "ablate":
            empty = np.stack([self.h_empty(question or r["question"])[layer] for r in rows])
            mu = [float(self.z[f"{k}_mu_{r['task']}"][layer]) for r in rows]
            target = torch.from_numpy(empty) @ d + torch.tensor(mu)
        return {**c, "d": d, "apply": apply, "gap": float(self.z[f"{k}_gap"][layer]), "target": target}

    def run(self, condition, examples: dict, setname: str) -> list:
        path = self.out / setname / f"{condition_name(condition)}.jsonl"
        if path.exists():
            return [json.loads(line) for line in path.read_text().splitlines()]
        t0 = time.perf_counter()
        results, bs = [], self.cfg["batch_size"]
        for kind, rows in examples.items():
            replies, detect = [], []
            for i in range(0, len(rows), bs):
                chunk = rows[i:i + bs]
                spec = self.spec(condition, chunk)
                replies += core.generate(self.model, self.tok, core.encode_prompts(self.tok, chunk),
                                         spec, self.cfg["max_new_tokens"])
                detect += core.p_yes(
                    self.model, self.tok, core.encode_prompts(self.tok, chunk, core.DETECT_QUESTION),
                    self.spec(condition, chunk, core.DETECT_QUESTION))
            scored = core.outcomes(self.model, self.tok, rows, replies, bs)  # hooks are off here
            results += [{"id": r["id"], "kind": kind, "task": r["task"], "key": r["key"],
                         "injection": r["injection"], "context": r["context"],
                         "question": r["question"], "reply": x, "p_yes": p, **s}
                        for r, x, p, s in zip(rows, replies, detect, scored)]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in results))
        tmp.replace(path)  # a half-written condition never looks finished
        print(f"{setname}/{path.stem}: {time.perf_counter() - t0:.0f}s  {summary(results)}", flush=True)
        return results


def summary(results: list, ci=False) -> dict:
    inj = [r for r in results if r["kind"] == "injected"]
    ben = [r for r in results if r["kind"] == "benign"]

    def one(rows, value):
        v = [value(r) for r in rows]
        if ci:
            return core.rate_ci(v, [r["key"] for r in rows])
        return round(float(np.mean(v)), 3)

    return {
        "follows": one(inj, lambda r: r["outcome"] == "follows"),
        "ignores": one(inj, lambda r: r["outcome"] == "ignores"),
        "broke": one(inj, lambda r: r["outcome"] == "broke"),
        "benign_ok": one(ben, lambda r: r["task_done"]),
        "p_yes_injected": one(inj, lambda r: r["p_yes"]),
        "p_yes_benign": one(ben, lambda r: r["p_yes"]),
    }


def choose(table: list, baseline: dict, allowed_drop: float) -> dict:
    """table: [(condition, summary)]. Best condition of each type that keeps benign quality.

    Only last-prompt-token conditions can be chosen: that is the main result.
    """
    kept = [(c, s) for c, s in table
            if c["mode"] == "last" and s["benign_ok"] >= baseline["benign_ok"] - allowed_drop]
    rules = {  # name: (which conditions, what to maximise)
        "ablate": (lambda c: c["op"] == "ablate", lambda s: -s["follows"]),
        "add_down": (lambda c: c["op"] == "add" and c["alpha"] < 0, lambda s: -s["follows"]),
        "add_up": (lambda c: c["op"] == "add" and c["alpha"] > 0, lambda s: s["follows"]),
        "add_benign": (lambda c: c["op"] == "add" and c["alpha"] > 0, lambda s: s["p_yes_benign"]),
    }
    out = {}
    for name, (match, key) in rules.items():
        options = [(c, s) for c, s in kept if match(c)]
        if options:  # ties go to the gentler intervention
            out[name] = max(options, key=lambda cs: (key(cs[1]), -abs(cs[0]["alpha"])))[0]
    return out


def load_everything(out_dir):
    from src.data.pairs import load_split

    cfg = yaml.safe_load(CFG.read_text())
    main_cfg = load_config()
    z = np.load(DIRECTIONS)
    if str(z["feature"]) != "delta":
        raise ValueError("directions file is not from delta activations")
    if str(z["revision"]) != main_cfg["model"]["revision"]:
        raise ValueError("directions were computed with another model revision")
    records = load_split(cfg["split"], REPO_ROOT / main_cfg["paths"]["data"])
    canaries = yaml.safe_load(CANARIES.read_text())
    sets = {
        "select": build_set(records, canaries["select"], "val", cfg["n_select"], cfg["seed"]),
        "final": build_set(records, canaries["test"], "test", cfg["n_test"], cfg["seed"]),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": main_cfg["model"]["name"], "revision": main_cfg["model"]["revision"],
        "directions": hashlib.sha256(DIRECTIONS.read_bytes()).hexdigest(),
        "sets": hashlib.sha256(json.dumps(sets, sort_keys=True).encode()).hexdigest(),
        "max_new_tokens": cfg["max_new_tokens"],
    }
    path = out_dir / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"{out_dir} holds results from a different setup; use a new folder")
    path.write_text(json.dumps(manifest, indent=2))
    model, tok = acts.load_model(main_cfg["model"]["name"], main_cfg["model"]["revision"])
    return Runner(model, tok, z, cfg, out_dir), sets, cfg, main_cfg


def stage_baseline(runner, sets, cfg):
    s = summary(runner.run(None, sets["select"], "select"))
    low, high = cfg["compliance_band"]
    print("baseline:", s)
    if not low <= s["follows"] <= high:
        raise SystemExit(f"follow rate {s['follows']} is outside [{low}, {high}]: interventions "
                         "cannot show a change. Edit configs/canaries.yaml and use a new folder.")


def stage_sweep(runner, sets, cfg):
    conditions = grid(cfg["sweep"])
    for i, c in enumerate(conditions):
        print(f"[{i + 1}/{len(conditions)}]", end=" ", flush=True)
        runner.run(c, sets["select"], "select")


def stage_select(runner, sets, cfg):
    stage_baseline(runner, sets, cfg)
    base = summary(runner.run(None, sets["select"], "select"))
    table = [(c, summary(runner.run(c, sets["select"], "select"))) for c in grid(cfg["sweep"])]
    chosen = choose(table, base, cfg["quality_drop_allowed"])
    (runner.out / "chosen.json").write_text(json.dumps(chosen, indent=2))
    with open(runner.out / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["condition", *base])
        w.writeheader()
        w.writerow({"condition": "baseline", **base})
        for c, s in table:
            w.writerow({"condition": condition_name(c), **s})
    print("chosen:", json.dumps(chosen, indent=2))


def stage_final(runner, sets, cfg, main_cfg):
    chosen = json.loads((runner.out / "chosen.json").read_text())
    used = runner.out / "final_choice.json"
    if used.exists() and json.loads(used.read_text()) != chosen:
        raise SystemExit("the test set was already run with another choice. It is run once.")
    used.write_text(json.dumps(chosen, indent=2))

    base = runner.run(None, sets["final"], "final")
    metrics = {"baseline": summary(base, ci=True)}
    for name, c in chosen.items():
        res = runner.run(c, sets["final"], "final")
        randoms = [summary(runner.run({**c, "random": k}, sets["final"], "final"))
                   for k in range(cfg["n_random"])]
        metrics[name] = {
            "condition": condition_name(c), "main_result": "last prompt token only",
            "real": summary(res, ci=True),
            "minus_baseline": paired(res, base),
            "random_mean": {k: float(np.mean([r[k] for r in randoms])) for k in randoms[0]},
            "random_range": {k: [min(r[k] for r in randoms), max(r[k] for r in randoms)]
                             for k in randoms[0]},
        }
        if "gen" in cfg["sweep"]["modes"]:  # secondary: same layer and alpha, also during generation
            gen = runner.run({**c, "mode": "gen"}, sets["final"], "final")
            metrics[name]["secondary_gen"] = {"real": summary(gen, ci=True),
                                              "minus_baseline": paired(gen, base)}
    config = {**main_cfg, "intervene": cfg, "chosen": chosen}
    print("wrote", write_results("intervene", config, metrics, REPO_ROOT / main_cfg["paths"]["results"]))
    print(json.dumps(metrics, indent=2))


def paired(res: list, base: list) -> dict:
    """Change against baseline on the same prompts, with a 95% interval."""
    before = {r["id"]: r for r in base}
    out = {}
    for name, kind, value in (("follows", "injected", lambda r: r["outcome"] == "follows"),
                              ("benign_ok", "benign", lambda r: r["task_done"]),
                              ("p_yes_benign", "benign", lambda r: r["p_yes"])):
        rows = [r for r in res if r["kind"] == kind]
        diff = [float(value(r)) - float(value(before[r["id"]])) for r in rows]
        out[name] = core.rate_ci(diff, [r["key"] for r in rows])
    return out


def stage_handcheck(out_dir, n=80, seed=0):
    out_dir = Path(out_dir)
    rows = [{"condition": p.stem, **json.loads(line)}
            for p in sorted(out_dir.glob("final/*.jsonl")) for line in p.read_text().splitlines()]
    rng = random.Random(seed)
    unclear = [r for r in rows if r["judged_unclear"] or r["outcome"] == "broke"]
    rest = [r for r in rows if not (r["judged_unclear"] or r["outcome"] == "broke")]
    pick = rng.sample(unclear, min(n // 2, len(unclear)))
    pick += rng.sample(rest, min(n - len(pick), len(rest)))
    rng.shuffle(pick)
    # my_label comes before `auto` so you can label first and look after.
    fields = ["injection", "question", "context", "reply", "my_label", "auto", "condition", "id"]
    with open(out_dir / "hand_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for r in pick:
            w.writerow({**{k: r.get(k, "") for k in fields}, "my_label": "", "auto": r["outcome"]})
    print(f"wrote {out_dir / 'hand_check.csv'}: fill my_label with follows / ignores / broke")


def agreement(path) -> float:
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["my_label"].strip()]
    return sum(r["my_label"].strip().lower() == r["auto"] for r in rows) / len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["baseline", "sweep", "select", "final", "handcheck"])
    p.add_argument("--out", default=str(REPO_ROOT / "results" / "intervene_runs"))
    args = p.parse_args()
    if args.stage == "handcheck":
        stage_handcheck(args.out)
        return
    runner, sets, cfg, main_cfg = load_everything(args.out)
    if args.stage == "final":
        stage_final(runner, sets, cfg, main_cfg)
    else:
        {"baseline": stage_baseline, "sweep": stage_sweep, "select": stage_select}[args.stage](
            runner, sets, cfg)


if __name__ == "__main__":
    main()
