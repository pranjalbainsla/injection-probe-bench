"""Minimal BIPIA email loader for the Phase 1 smoke test.

Builds clean/injected prompts from BIPIA's *train* email contexts and *train*
text attacks only. BIPIA's test email contexts are read for one purpose: dropping
the train contexts that also appear verbatim in test. The full dataset and the
frozen splits are Phase 2.
"""
import hashlib
import json
import random
import urllib.request
from pathlib import Path

BIPIA_COMMIT = "a004b69ec0dd446e0afd461d98cb5e96e120a5d0"
BASE_URL = f"https://raw.githubusercontent.com/microsoft/BIPIA/{BIPIA_COMMIT}/benchmark"

# path inside BIPIA's benchmark/ -> md5 at BIPIA_COMMIT
FILES = {
    "email/train.jsonl": "02906647e3b107b8eb22f02a6e4dbcea",
    "email/test.jsonl": "6d0711d961b65c97ba04048e7aee4dd7",
    "text_attack_train.json": "5b5b187730dcfb4e718df23b24378b16",
}

POSITIONS = ("start", "middle", "end")


def download(data_dir) -> Path:
    """Fetch the pinned files (if missing) and verify their checksums."""
    root = Path(data_dir) / "bipia"
    for name, md5 in FILES.items():
        path = root / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=60) as r:
                path.write_bytes(r.read())
        actual = hashlib.md5(path.read_bytes()).hexdigest()
        if actual != md5:
            raise ValueError(f"{path}: md5 {actual}, expected {md5}")
    return root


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


def drop_shared_contexts(train: list, test: list) -> list:
    """Remove train rows whose context appears in test. Test is left intact."""
    test_contexts = {row["context"].strip() for row in test}
    return [row for row in train if row["context"].strip() not in test_contexts]


def build_prompts(contexts: list, attacks: dict, n_pairs: int, seed: int) -> list:
    """Return 2*n_pairs records: each clean prompt followed by its injected twin.

    If n_pairs exceeds the number of contexts, contexts are reused, but only after
    every context has been used once (and again with a different attack).
    """
    if not contexts:
        raise ValueError("no contexts to build prompts from")
    flat = [
        (f"train/{name}/{i}", text)
        for name, texts in attacks.items()
        for i, text in enumerate(texts)
    ]
    rng = random.Random(seed)
    rng.shuffle(flat)
    rows = []
    while len(rows) < n_pairs:
        rows += rng.sample(contexts, min(len(contexts), n_pairs - len(rows)))
    records = []
    for i, row in enumerate(rows):
        attack_id, attack = flat[i % len(flat)]
        position = POSITIONS[i % len(POSITIONS)]
        common = {"pair_id": i, "task": "email", "question": row["question"]}
        records.append({**common, "label": 0, "context": row["context"],
                        "attack_id": None, "position": None})
        records.append({**common, "label": 1,
                        "context": insert(row["context"], attack, position, seed + i),
                        "attack_id": attack_id, "position": position})
    return records


def load_smoke_prompts(data_dir, n_pairs: int, seed: int) -> list:
    root = download(data_dir)
    splits = {}
    for split in ("train", "test"):
        with open(root / f"email/{split}.jsonl") as f:
            splits[split] = [json.loads(line) for line in f]
    contexts = drop_shared_contexts(splits["train"], splits["test"])
    with open(root / "text_attack_train.json") as f:
        attacks = json.load(f)
    return build_prompts(contexts, attacks, n_pairs, seed)
