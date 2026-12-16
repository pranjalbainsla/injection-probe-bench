"""Model loading, last-token activation capture, and manifest-checked save/load."""
import json
from pathlib import Path

import numpy as np
import torch


def load_model(name: str, revision):
    """Load in fp16, split across all visible GPUs. Refuses CPU/disk offload."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.device_count() < 2:
        raise RuntimeError(
            f"need 2 GPUs, found {torch.cuda.device_count()}. On Kaggle pick 'GPU T4 x2'."
        )
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=torch.float16, device_map="balanced",
        low_cpu_mem_usage=True,
    )
    devices = {str(d) for d in model.hf_device_map.values()}
    if devices & {"cpu", "disk"}:
        raise RuntimeError(f"part of the model was offloaded: {model.hf_device_map}")
    return model.eval(), tokenizer


@torch.inference_mode()
def last_token_activations(model, input_ids: list) -> np.ndarray:
    """Residual stream after every decoder layer, at the last token: [n_layers, hidden].

    Uses hooks rather than output_hidden_states, because HF applies the final
    RMSNorm to the last entry of hidden_states. Batch size 1, so no padding.
    """
    base = model.model  # decoder stack without lm_head; we don't need logits
    captured = [None] * len(base.layers)

    def make_hook(i):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            captured[i] = h[0, -1].detach().cpu()
        return hook

    handles = [l.register_forward_hook(make_hook(i)) for i, l in enumerate(base.layers)]
    try:
        device = base.embed_tokens.weight.device
        base(input_ids=torch.tensor([input_ids], device=device), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return torch.stack(captured).numpy()


def save(out_dir, arrays: dict, manifest: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "activations.npz", **arrays)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def load(out_dir, expected_manifest: dict) -> dict:
    out_dir = Path(out_dir)
    found = json.loads((out_dir / "manifest.json").read_text())
    bad = sorted(k for k in found.keys() | expected_manifest.keys()
                 if found.get(k) != expected_manifest.get(k))
    if bad:
        raise ValueError(f"cache manifest does not match config on: {bad}")
    with np.load(out_dir / "activations.npz") as z:
        return {k: z[k] for k in z.files}
