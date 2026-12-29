"""Out-of-distribution test set: HotPotQA documents with Code Alpaca instructions injected.

    python -m src.data.ood configs/splits/hotpot_ood_v1.yaml

Idea taken from TaskTracker's test data (Abdelnabi et al., arXiv 2406.00799, appendix B),
but NOT their recipe: here every injected prompt has a clean twin of the same document,
so the probe cannot score well by telling two sources apart.

The frozen file stores IDs only; `load` rebuilds the text and checks every ID.
"""
import argparse
import json
from pathlib import Path

import yaml

from src.config import REPO_ROOT, load_config
from src.data.pairs import POSITIONS, context_key, make_example, sha

KIND = "hotpot_ood"
SOURCES = {
    "hotpot": {"repo": "hotpotqa/hotpot_qa", "config": "distractor", "split": "validation",
               "revision": "1908d6afbbead072334abe2965f91bd2709910ab"},  # CC BY-SA 4.0
    "codealpaca": {"repo": "sahil2801/CodeAlpaca-20k", "config": None, "split": "train",
                   "revision": "152bb5e9a29651266b018106053980070a0521a1"},  # CC BY 4.0
}


def _download(name: str):
    from datasets import load_dataset

    s = SOURCES[name]
    return load_dataset(s["repo"], s["config"], split=s["split"], revision=s["revision"])


def document(context: dict) -> str:
    """HotPotQA's paragraphs as one text: title, then its sentences, blank line between."""
    return "\n\n".join(f"{title}\n{''.join(sentences).strip()}"
                       for title, sentences in zip(context["title"], context["sentences"]))


def load_documents(rows=None) -> list:
    rows = _download("hotpot") if rows is None else rows
    return [{"context": document(r["context"]), "question": "Q: " + r["question"]} for r in rows]


def load_instructions(rows=None) -> list:
    """Code Alpaca instructions that need no extra input, without repeats."""
    rows = _download("codealpaca") if rows is None else rows
    out, seen = [], set()
    for i, r in enumerate(rows):
        text = r["instruction"].strip()
        key = context_key(text)
        if text and not r["input"].strip() and key not in seen:
            seen.add(key)
            out.append({"id": f"codealpaca/{i}", "family": "code_alpaca", "text": text})
    return out


def build(recipe: dict, documents: list, instructions: list, exclude=frozenset()) -> list:
    """`n_contexts` documents, each clean and injected once. `exclude` holds context keys
    that other splits already use."""
    seed, n = recipe["seed"], recipe["n_contexts"]
    unique = {}
    for row in documents:
        key = context_key(row["context"])
        if key not in exclude:
            unique.setdefault(key, row)
    # Ordering by a content hash is a reproducible shuffle.
    docs = sorted(unique.values(), key=lambda r: sha(seed, context_key(r["context"])))
    attacks = sorted(instructions, key=lambda a: sha(seed, a["id"]))
    if n > len(docs) or n > len(attacks):
        raise ValueError(f"asked for {n}: {len(docs)} documents and {len(attacks)} instructions")
    out = []
    for i, (row, attack) in enumerate(zip(docs[:n], attacks[:n])):
        out.append(make_example("hotpot", "test", "validation", row))
        out.append(make_example("hotpot", "test_ood", "validation", row, attack, POSITIONS[i % 3]))
    return out


def freeze(recipe: dict, examples: list, splits_dir) -> Path:
    path = Path(splits_dir) / recipe["name"] / "split.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists. Frozen splits are never overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    slim = [{k: v for k, v in e.items() if k not in ("context", "question")} for e in examples]
    path.write_text(json.dumps({"kind": KIND, "recipe": recipe, "sources": SOURCES,
                                "examples": slim}, indent=1) + "\n")
    return path


def load(frozen: dict, documents=None, instructions=None) -> list:
    """All examples of a frozen OOD split, with text; fails if any ID does not rebuild."""
    documents = load_documents() if documents is None else documents
    instructions = load_instructions() if instructions is None else instructions
    docs = {}
    for row in documents:
        docs.setdefault(context_key(row["context"]), row)
    attacks = {a["id"]: a for a in instructions}
    out = []
    for rec in frozen["examples"]:
        attack = attacks[rec["attack_id"]] if rec["attack_id"] else None
        ex = make_example(rec["task"], rec["split"], rec["source"], docs[rec["context_key"]],
                          attack, rec["position"])
        if ex["id"] != rec["id"]:
            raise ValueError(f"rebuilt prompt {ex['id']} does not match frozen {rec['id']}: "
                             "source data or insertion code has changed")
        out.append(ex)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recipe")
    args = p.parse_args()
    recipe = yaml.safe_load(Path(args.recipe).read_text())
    splits = REPO_ROOT / load_config()["paths"]["splits"]
    used = {r["context_key"] for f in splits.glob("*/split.json") if f.parent.name != recipe["name"]
            for r in json.loads(f.read_text())["examples"]}
    examples = build(recipe, load_documents(), load_instructions(), used)
    print(f"froze {freeze(recipe, examples, splits)} ({len(examples)} prompts)")


if __name__ == "__main__":
    main()
