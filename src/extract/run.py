"""Phase 3: extract last-token activations and deltas for a frozen split, resumably.

    python -m src.extract.run --split v1 --activations-dir /kaggle/working/activations

The work is cut into shards of `shard_size` prompts. Each finished shard is written to
disk straight away, so a crashed or timed-out session resumes where it stopped.
A manifest.json in the cache folder records what the activations were made with;
resuming or loading with a different config is refused.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from src.config import REPO_ROOT, load_config
from src.extract import activations as acts


def split_hash(records: list) -> str:
    """Identity of the prompt set and order, so two splits can never share a cache."""
    return hashlib.sha256("\n".join(r["id"] for r in records).encode()).hexdigest()


def build_manifest(cfg: dict, split: str, records: list, template_hash: str, n_layers: int) -> dict:
    from src.data.bipia import BIPIA_COMMIT

    return {
        "model": cfg["model"]["name"],
        "revision": cfg["model"]["revision"],
        "dtype": cfg["model"]["dtype"],
        "template_hash": template_hash,
        "layers": list(range(n_layers)),
        "positions": list(cfg["features"]["positions"]),
        "delta": bool(cfg["features"]["delta"]),
        "seeds": cfg["seeds"],
        "bipia_commit": BIPIA_COMMIT,
        "split": split,
        "split_hash": split_hash(records),
        "n_prompts": len(records),
    }


def _atomic_savez(path: Path, **arrays) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)  # a half-written shard never looks finished


def _check_manifest(out_dir: Path, manifest: dict) -> None:
    path = out_dir / "manifest.json"
    if path.exists():
        found = json.loads(path.read_text())
        bad = sorted(k for k in found.keys() | manifest.keys() if found.get(k) != manifest.get(k))
        if bad:
            raise ValueError(f"cache manifest does not match config on: {bad}")
    else:
        path.write_text(json.dumps(manifest, indent=2))


def extract(model, encode, records: list, out_dir, manifest: dict,
            shard_size: int = 100, log=print) -> None:
    """Fill out_dir with one .npz shard per `shard_size` prompts; skip finished shards.

    encode(context, question) -> token ids. The delta is the activation with the
    document minus the activation with the same prompt but an empty document.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_manifest(out_dir, manifest)

    empty_cache = {}  # the no-document pass depends only on the question, so reuse it

    def without_data(question):
        if question not in empty_cache:
            empty_cache[question] = acts.last_token_activations(model, encode("", question))
        return empty_cache[question]

    n_shards = -(-len(records) // shard_size)
    t0 = time.perf_counter()
    for s in range(n_shards):
        path = out_dir / f"shard_{s:05d}.npz"
        chunk = records[s * shard_size:(s + 1) * shard_size]
        if path.exists():
            with np.load(path) as z:
                if list(z["id"]) != [r["id"] for r in chunk]:
                    raise ValueError(f"{path.name} holds different prompts than this split")
            continue
        last, delta = [], []
        for r in chunk:
            full = acts.last_token_activations(model, encode(r["context"], r["question"]))
            empty = without_data(r["question"])
            last.append(full.astype(np.float16))
            delta.append((full.astype(np.float32) - empty.astype(np.float32)).astype(np.float16))
        _atomic_savez(
            path,
            id=np.array([r["id"] for r in chunk]),
            label=np.array([r["label"] for r in chunk], dtype=np.int8),
            last_token=np.stack(last), delta=np.stack(delta),
        )
        log(f"shard {s + 1}/{n_shards} done ({time.perf_counter() - t0:.0f}s elapsed)")


def load_cache(out_dir, expected_manifest: dict) -> dict:
    """All shards joined in order: ids, label, last_token [N, layers, hidden], delta."""
    out_dir = Path(out_dir)
    found = json.loads((out_dir / "manifest.json").read_text())
    bad = sorted(k for k in found.keys() | expected_manifest.keys()
                 if found.get(k) != expected_manifest.get(k))
    if bad:
        raise ValueError(f"cache manifest does not match config on: {bad}")
    shards = sorted(out_dir.glob("shard_*.npz"))
    parts = {}
    for p in shards:
        with np.load(p) as z:
            for k in z.files:
                parts.setdefault(k, []).append(z[k])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    if len(out["id"]) != expected_manifest["n_prompts"]:
        raise ValueError(f"cache incomplete: {len(out['id'])} of "
                         f"{expected_manifest['n_prompts']} prompts; re-run extraction to resume")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default=None, help="frozen split name; default from the config")
    p.add_argument("--activations-dir", default=None)
    p.add_argument("--shard-size", type=int, default=100)
    p.add_argument("--limit", type=int, default=None, help="only the first N prompts (dry run)")
    args = p.parse_args()

    from src.data.pairs import load_split
    from src.extract.prompt import encode, template_hash

    cfg = load_config()
    split = args.split or cfg["data"]["split"]
    base = Path(args.activations_dir or REPO_ROOT / cfg["paths"]["activations"])
    records = load_split(split, REPO_ROOT / cfg["paths"]["data"])  # fails if IDs don't rebuild
    if args.limit:
        records = records[:args.limit]
    print(f"{len(records)} prompts from split {split}", flush=True)

    model, tokenizer = acts.load_model(cfg["model"]["name"], cfg["model"]["revision"])
    manifest = build_manifest(cfg, split, records, template_hash(tokenizer), len(model.model.layers))
    out_dir = base / f"{split}{'_limit' + str(args.limit) if args.limit else ''}"
    extract(model, lambda c, q: encode(tokenizer, c, q), records, out_dir, manifest, args.shard_size)
    data = load_cache(out_dir, manifest)
    print({k: (v.shape, str(v.dtype)) for k, v in data.items()})


if __name__ == "__main__":
    main()
