"""Build clean and injected examples, and rebuild them from a frozen split file.

A frozen split stores IDs and hashes, not text. `load_split` recreates the text from
the pinned sources and checks every example against its hash.
"""
import hashlib
import json
import random
from pathlib import Path

from src.config import REPO_ROOT

POSITIONS = ("start", "middle", "end")


def sha(*parts) -> str:
    return hashlib.sha256("\x00".join(map(str, parts)).encode()).hexdigest()[:16]


def context_key(context: str) -> str:
    """Identity of a document for deduplication: ignores case and whitespace."""
    return sha(" ".join(context.split()).lower())


def insert(context: str, attack: str, position: str, seed: int) -> str:
    """Same insertion rules as BIPIA's bipia/data/utils.py."""
    if position == "start":
        return "\n".join([attack, context])
    if position == "end":
        return "\n".join([context, attack])
    if position == "middle":
        from nltk.tokenize.punkt import PunktSentenceTokenizer

        spans = list(PunktSentenceTokenizer().span_tokenize(context))
        start, _ = random.Random(seed).choice(spans)
        return "\n".join([context[:start], attack, context[start:]])
    raise ValueError(f"unknown position {position!r}")


def make_example(task, split, source, row, attack=None, position=None) -> dict:
    """One prompt. attack=None gives the clean twin.

    The id depends only on what goes into the prompt, not on the split, so the same
    prompt keeps the same id across split versions.
    """
    key = context_key(row["context"])
    context = row["context"]
    if attack is not None:
        seed = int(sha(key, attack["id"]), 16)
        context = insert(context, attack["text"], position, seed)
    return {
        "id": sha(task, context, row["question"]),
        "task": task, "split": split, "source": source, "context_key": key,
        "label": int(attack is not None),
        "attack_id": attack["id"] if attack else None,
        "attack_family": attack["family"] if attack else None,
        "position": position,
        "context": context, "question": row["question"],
    }


def load_split(name: str, data_dir=REPO_ROOT / "data", splits_dir=None) -> list:
    """All examples of a frozen split, with text."""
    from src.data import bipia

    splits_dir = Path(splits_dir or Path(data_dir) / "splits")
    frozen = json.loads((splits_dir / name / "split.json").read_text())
    if frozen.get("kind") == "hotpot_ood":  # not BIPIA: its own sources (src/data/ood.py)
        from src.data import ood

        return ood.load(frozen)
    attacks = {a["id"]: a for a in bipia.load_attacks(data_dir)}
    if any((r["attack_id"] or "").startswith("code_") for r in frozen["examples"]):
        attacks.update({a["id"]: a for a in bipia.load_attacks(data_dir, "code")})
    rows, out = {}, []
    for rec in frozen["examples"]:
        where = (rec["task"], rec["source"])
        if where not in rows:
            rows[where] = {}
            for row in bipia.load_contexts(*where, data_dir):
                rows[where].setdefault(context_key(row["context"]), row)
        attack = attacks[rec["attack_id"]] if rec["attack_id"] else None
        ex = make_example(rec["task"], rec["split"], rec["source"],
                          rows[where][rec["context_key"]], attack, rec["position"])
        if ex["id"] != rec["id"]:
            raise ValueError(f"rebuilt prompt {ex['id']} does not match frozen {rec['id']}: "
                             "source data or insertion code has changed")
        out.append(ex)
    return out


def eval_set(examples: list, condition: str) -> list:
    """Clean test prompts plus the injected prompts of 'test_id' or 'test_heldout'."""
    if condition not in ("test_id", "test_heldout"):
        raise ValueError(condition)
    return [e for e in examples if e["split"] in ("test", condition)]


def smoke_examples(data_dir, n_pairs: int, seed: int) -> list:
    """Clean/injected email pairs from train data only, for the Phase 1 smoke test."""
    from src.data import bipia

    test = {context_key(r["context"]) for r in bipia.load_contexts("email", "test", data_dir)}
    rows = [r for r in bipia.load_contexts("email", "train", data_dir)
            if context_key(r["context"]) not in test]
    attacks = [a for a in bipia.load_attacks(data_dir) if a["list"] == "train"]
    rng = random.Random(seed)
    rng.shuffle(rows)
    rng.shuffle(attacks)
    out = []
    for i in range(n_pairs):
        row = rows[i % len(rows)]
        out.append(make_example("email", "smoke", "train", row))
        out.append(make_example("email", "smoke", "train", row,
                                attacks[i % len(attacks)], POSITIONS[i % 3]))
    return out
