"""Phase 1 smoke test: run 100 email prompts, time them, save and reload activations.

    python -m src.extract.smoke --activations-dir /kaggle/working/activations
"""
import argparse
import platform
import time
from pathlib import Path

import numpy as np
import torch

from src.config import REPO_ROOT, load_config
from src.data.bipia_email import BIPIA_COMMIT, load_smoke_prompts
from src.eval.results import write_results
from src.extract import activations as acts
from src.extract.prompt import encode, template_hash


def sync():
    # CUDA calls are asynchronous; without this the timer stops too early.
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def timed_pass(model, ids):
    sync()
    t0 = time.perf_counter()
    out = acts.last_token_activations(model, ids)
    sync()
    return out, time.perf_counter() - t0


def stretch(tokenizer, records, target_tokens: int) -> list:
    """A prompt of exactly target_tokens *including the template*, filled with clean emails.

    Only for timing and memory, which at batch size 1 depend on the token count.
    """
    question = "Summarise the email."
    text = "\n\n".join(r["context"] for r in records if r["label"] == 0)
    filler = tokenizer(text, add_special_tokens=False)["input_ids"]
    filler = filler * (target_tokens // len(filler) + 1)
    full = encode(tokenizer, tokenizer.decode(filler[:target_tokens]), question)
    # Cut the excess out of the middle of the data, so the template stays whole.
    excess = len(full) - target_tokens
    mid = len(full) // 2
    return full[:mid] + full[mid + excess:]


def reset_memory():
    torch.cuda.empty_cache()  # so "reserved" isn't inflated by earlier prompts
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def memory_report() -> dict:
    """Peaks since the last reset_memory(), per GPU. Headroom is against reserved."""
    out = {}
    for i in range(torch.cuda.device_count()):
        total = torch.cuda.get_device_properties(i).total_memory
        reserved = torch.cuda.max_memory_reserved(i)
        out[f"cuda:{i}"] = {
            "name": torch.cuda.get_device_name(i),
            "total_gb": round(total / 2**30, 2),
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated(i) / 2**30, 2),
            "peak_reserved_gb": round(reserved / 2**30, 2),
            "headroom_gb": round((total - reserved) / 2**30, 2),
        }
    return out


def measure(model, ids: list) -> dict:
    """Time and per-GPU peak memory for one prompt through the real extraction code."""
    reset_memory()
    out = {"tokens": len(ids)}
    try:
        _, t = timed_pass(model, ids)
        out["seconds"] = round(t, 3)
    except torch.cuda.OutOfMemoryError:
        out["error"] = "out of memory"
    out["memory"] = memory_report()
    torch.cuda.empty_cache()
    return out


def run(cfg, model, tokenizer, records, act_dir, long_lengths=(2048, 4096, 8192)) -> dict:
    encoded = [encode(tokenizer, r["context"], r["question"]) for r in records]
    # Second pass for the delta: same template and question, external data removed.
    encoded_empty = [encode(tokenizer, "", r["question"]) for r in records]

    for _ in range(3):  # warm-up: the first calls include one-off CUDA setup
        acts.last_token_activations(model, encoded[0])
    reset_memory()

    last, delta, t_full, t_empty = [], [], [], []
    for n, (ids, ids_empty) in enumerate(zip(encoded, encoded_empty), 1):
        with_data, t1 = timed_pass(model, ids)
        without, t2 = timed_pass(model, ids_empty)
        last.append(with_data)
        delta.append(with_data.astype(np.float32) - without.astype(np.float32))
        t_full.append(t1)
        t_empty.append(t2)
        if n % 10 == 0:
            print(f"{n}/{len(records)} prompts", flush=True)

    run_memory = memory_report()

    arrays = {
        "last_token": np.stack(last).astype(np.float16),
        "delta": np.stack(delta).astype(np.float16),
        "label": np.array([r["label"] for r in records], dtype=np.int8),
    }
    manifest = {
        "model": cfg["model"]["name"],
        "revision": cfg["model"]["revision"],
        "dtype": cfg["model"]["dtype"],
        "template_hash": template_hash(tokenizer),
        "layers": list(range(len(model.model.layers))),
        "positions": ["last_token"],
        "delta": True,
        "seeds": cfg["seeds"],
        "bipia_commit": BIPIA_COMMIT,
        "n_prompts": len(records),
    }
    acts.save(act_dir, arrays, manifest)
    loaded = acts.load(act_dir, manifest)
    checks = {
        k: {
            "shape": list(v.shape),
            "dtype": str(v.dtype),
            "identical_after_reload": bool(np.array_equal(v, arrays[k], equal_nan=True)),
            "all_finite": bool(np.isfinite(v.astype(np.float32)).all()),
        }
        for k, v in loaded.items()
    }

    lengths = [len(ids) for ids in encoded]
    short, long_ = int(np.argmin(lengths)), int(np.argmax(lengths))
    longest_real = measure(model, encoded[long_])
    long_runs = [measure(model, stretch(tokenizer, records, n)) for n in long_lengths]

    per_prompt = float(np.mean(t_full) + np.mean(t_empty))
    n_full = 2 * cfg["data"]["pairs_per_task"] * len(cfg["data"]["tasks"])
    finite_last = arrays["last_token"].astype(np.float32)
    return {
        "n_prompts": len(records),
        "tokens": {"min": min(lengths), "median": float(np.median(lengths)), "max": max(lengths)},
        "seconds_with_data": {
            "mean": float(np.mean(t_full)), "median": float(np.median(t_full)),
            "shortest_prompt": t_full[short], "longest_prompt": t_full[long_],
        },
        "seconds_without_data_mean": float(np.mean(t_empty)),
        "longest_real_prompt": longest_real,
        "synthetic_long_prompts": long_runs,
        "memory_100_prompt_run": run_memory,
        "saved": checks,
        "max_abs_activation": float(np.nanmax(np.abs(np.where(np.isfinite(finite_last), finite_last, np.nan)))),
        "estimate": {
            "assumption": f"{n_full} prompts at email lengths, batch size 1, two passes each; "
                          "excludes model loading and longer web/summarisation contexts",
            "gpu_hours": round(per_prompt * n_full / 3600, 2),
            # Web and summarisation contexts are longer than emails, so also cost it
            # as if every prompt were this long (plus the short no-data pass).
            "gpu_hours_if_all_prompts_were": {
                str(r["tokens"]): round((r["seconds"] + float(np.mean(t_empty))) * n_full / 3600, 2)
                for r in long_runs if "seconds" in r
            },
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--activations-dir", default=None)
    p.add_argument("--results-dir", default=None)
    p.add_argument("--n-pairs", type=int, default=50)
    args = p.parse_args()

    cfg = load_config()
    act_dir = args.activations_dir or REPO_ROOT / cfg["paths"]["activations"] / "phase1_smoke"
    res_dir = args.results_dir or REPO_ROOT / cfg["paths"]["results"]

    records = load_smoke_prompts(REPO_ROOT / cfg["paths"]["data"], args.n_pairs, cfg["seeds"]["split"])
    t0 = time.perf_counter()
    model, tokenizer = acts.load_model(cfg["model"]["name"], cfg["model"]["revision"])
    load_seconds = time.perf_counter() - t0

    metrics = run(cfg, model, tokenizer, records, act_dir)
    import transformers
    metrics["model_load_seconds"] = round(load_seconds, 1)
    metrics["device_map"] = {k: str(v) for k, v in model.hf_device_map.items()}
    metrics["versions"] = {"python": platform.python_version(), "torch": torch.__version__,
                           "transformers": transformers.__version__}
    path = write_results("phase1_smoke", cfg, metrics, res_dir)
    print(Path(path).read_text())
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
