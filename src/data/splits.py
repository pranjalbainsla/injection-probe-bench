"""Turn a split recipe (configs/splits/*.yaml) into a frozen split.

    python -m src.data.splits configs/splits/v1.yaml --preview
    python -m src.data.splits configs/splits/v1.yaml
    python -m src.data.splits configs/splits/v1.yaml --preview --tasks email summarisation
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from src.config import REPO_ROOT, load_config
from src.data import bipia
from src.data.pairs import POSITIONS, context_key, make_example, sha

# injected split -> which of BIPIA's two attack lists it draws from
ATTACK_LIST = {"train": "train", "val": "train", "test_id": "train", "test_heldout": "test"}


def attack_cycle(attacks: list, which: str, seed) -> list:
    """Attacks of one list, ordered so any 15 in a row cover all 15 types."""
    by_type = defaultdict(list)
    for a in attacks:
        if a["list"] == which:
            by_type[a["type"]].append(a)
    rng = random.Random(seed)
    types = sorted(by_type)
    rng.shuffle(types)
    for t in types:
        rng.shuffle(by_type[t])
    longest = max(map(len, by_type.values()))
    return [by_type[t][i] for i in range(longest) for t in types if i < len(by_type[t])]


def build(recipe: dict, load_contexts, attacks: list, too_long) -> tuple:
    """Return (examples, dropped). Pure: all I/O comes in through the arguments.

    too_long(row) -> True if the context's prompts would not fit in max_tokens.
    """
    seed = recipe["seed"]
    examples, dropped, taken = [], Counter(), set()
    for task, spec in recipe["tasks"].items():
        sources = {r["source"] for r in spec["clean"]}
        # Test documents are off limits to train-source rows, whether or not they get used.
        test_keys = {context_key(r["context"]) for r in load_contexts(task, "test")}
        pools = {}
        for source in sorted(sources):
            unique = {}
            for row in load_contexts(task, source):
                key = context_key(row["context"])
                if key in unique:
                    dropped[task, source, "duplicate context"] += 1
                else:
                    unique[key] = row
            pool = []
            for key, row in unique.items():
                if source != "test" and key in test_keys:
                    dropped[task, source, "also in BIPIA test"] += 1
                elif key in taken:
                    dropped[task, source, "used by an earlier task"] += 1
                elif too_long(row):
                    dropped[task, source, "too long"] += 1
                else:
                    pool.append(row)
            # Order by a hash of the content, so editing one row of the recipe
            # doesn't reshuffle everything else.
            pool.sort(key=lambda r: sha(seed, context_key(r["context"])))
            pools[source] = pool

        slots = Counter()  # injected prompts made so far, per split
        for cell in spec["clean"]:
            pool, n = pools[cell["source"]], cell["n"]
            n = len(pool) if n is None else n
            if n > len(pool):
                raise ValueError(f"{task}/{cell['split']}: asked for {n} contexts from "
                                 f"{cell['source']}, only {len(pool)} left")
            chosen, pools[cell["source"]] = pool[:n], pool[n:]
            for row in chosen:
                taken.add(context_key(row["context"]))
                examples.append(make_example(task, cell["split"], cell["source"], row))
                for split, k in cell.get("inject", {}).items():
                    cycle = attack_cycle(attacks, ATTACK_LIST[split], sha(seed, task, split))
                    for _ in range(k):
                        j = slots[split]
                        slots[split] += 1
                        position = POSITIONS[(j + j // len(cycle)) % 3]
                        examples.append(make_example(task, split, cell["source"], row,
                                                     cycle[j % len(cycle)], position))
    return examples, dropped


def summary(examples: list, dropped: Counter) -> str:
    counts = Counter((e["split"], e["task"], e["label"]) for e in examples)
    lines = [f"{'split':<14}{'task':<16}{'clean':>7}{'injected':>10}"]
    for split, task in sorted({(s, t) for s, t, _ in counts}):
        lines.append(f"{split:<14}{task:<16}{counts[split, task, 0]:>7}{counts[split, task, 1]:>10}")
    lines.append(f"total prompts: {len(examples)}")
    lines.append("dropped:" if dropped else "dropped: nothing")
    for (task, source, why), n in sorted(dropped.items()):
        lines.append(f"  {task} ({source}): {n} {why}")
    return "\n".join(lines)


def length_filter(recipe, cfg, attacks):
    """A too_long(row) function that counts real tokens with the model's tokenizer."""
    from transformers import AutoTokenizer

    from src.extract.prompt import encode

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])
    longest_attack = max(len(tok(a["text"], add_special_tokens=False)["input_ids"]) for a in attacks)
    margin = longest_attack + 16  # room for any attack plus the newlines around it
    return lambda row: len(encode(tok, row["context"], row["question"])) + margin > recipe["max_tokens"]


def freeze(recipe: dict, examples: list, splits_dir) -> Path:
    out = Path(splits_dir) / recipe["name"]
    path = out / "split.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists. Frozen splits are never overwritten: "
                              "copy the recipe and give it a new `name`.")
    out.mkdir(parents=True, exist_ok=True)
    slim = [{k: v for k, v in e.items() if k not in ("context", "question")} for e in examples]
    path.write_text(json.dumps({"recipe": recipe, "bipia_commit": bipia.BIPIA_COMMIT,
                                "examples": slim}, indent=1) + "\n")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recipe")
    p.add_argument("--preview", action="store_true", help="print counts, write no split file")
    p.add_argument("--tasks", nargs="+", help="preview only these tasks")
    args = p.parse_args()
    if args.tasks and not args.preview:
        p.error("--tasks is only for --preview; a frozen split must contain the whole recipe")

    cfg = load_config()
    recipe = yaml.safe_load(Path(args.recipe).read_text())
    if args.tasks:
        recipe["tasks"] = {t: recipe["tasks"][t] for t in args.tasks}
    data_dir = REPO_ROOT / cfg["paths"]["data"]
    attacks = bipia.load_attacks(data_dir, recipe.get("attacks", "text"))
    examples, dropped = build(recipe, lambda t, s: bipia.load_contexts(t, s, data_dir),
                              attacks, length_filter(recipe, cfg, attacks))
    print(summary(examples, dropped))
    if not args.preview:
        print(f"\nfroze {freeze(recipe, examples, REPO_ROOT / cfg['paths']['splits'])}")


if __name__ == "__main__":
    main()
