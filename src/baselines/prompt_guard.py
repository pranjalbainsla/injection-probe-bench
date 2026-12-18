"""Llama Prompt Guard 2 (86M) as a black-box baseline, chunked for long prompts.

Prompt Guard 2 reads at most 512 tokens. Our prompts are longer, so the token ids are cut
into overlapping windows, each window is scored, and the prompt's score is the HIGHEST
window score. Overlap exists so an injection that straddles a cut still sits whole inside
one window; with overlap >= the injection's length it cannot be split across every window.

The text it sees is the same prompt text the probe saw (see `plain_text`), without the
Qwen chat-template special tokens, which a BERT-style classifier was never trained on.

Cost: every window is one forward pass, so `extra_forward_passes` = number of windows.
"""
import time

import pandas as pd

from src.extract import prompt as qwen_prompt

MODEL_ID = "meta-llama/Llama-Prompt-Guard-2-86M"  # gated: needs an accepted licence + HF token
MAX_LEN = 512                                     # model limit, special tokens included


def plain_text(context: str, question: str) -> str:
    """The probe's prompt (system + context, then the question) as plain text."""
    return qwen_prompt.SYSTEM.format(context=context) + "\n\n" + qwen_prompt.USER.format(question=question)


def chunk_ids(ids: list, window: int, overlap: int) -> list:
    """Cut `ids` into windows of at most `window` ids; neighbours share `overlap` ids.

    The last window is always flush with the end, so no tail is dropped. A short input
    gives a single window (never an empty list).
    """
    if overlap >= window:
        raise ValueError("overlap must be smaller than the window")
    if len(ids) <= window:
        return [list(ids)]
    step = window - overlap
    starts = list(range(0, len(ids) - window, step))
    starts.append(len(ids) - window)
    return [list(ids[s:s + window]) for s in starts]


def score_ids(ids: list, score_window, window: int, overlap: int) -> dict:
    """Max of `score_window(window_ids)` over the overlapping windows of one prompt."""
    windows = chunk_ids(ids, window, overlap)
    scores = [score_window(w) for w in windows]
    return {"score": max(scores), "n_chunks": len(windows), "chunk_scores": scores}


def hf_token():
    """HF_TOKEN from the environment (Kaggle: add it as a secret and export it) or a .env line."""
    import os
    from src.config import REPO_ROOT
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    env = REPO_ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip("\"'")
    return None  # falls back to a token saved by `hf auth login`, if any


def load(token=None, device="cpu"):
    """(tokenizer, model) for Prompt Guard 2. Token: Kaggle secret or an untracked .env."""
    token = token or hf_token()
    import torch  # noqa: F401  (fail early with a clear error if torch is missing)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, token=token)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, token=token)
    return tok, model.to(device).eval()


def with_special_tokens(tok, ids: list) -> list:
    """[CLS] ids [SEP]. Done by hand because transformers 5 dropped build_inputs_with_special_tokens
    from this (DeBERTa-v2) tokenizer."""
    return [tok.cls_token_id, *ids, tok.sep_token_id]


def make_window_scorer(tok, model):
    """Function: window token ids (no special tokens) -> P(malicious) in [0, 1]."""
    import torch

    device = next(model.parameters()).device

    @torch.inference_mode()
    def score_window(window_ids):
        # Add [CLS]/[SEP] back around the window, then one forward pass.
        ids = with_special_tokens(tok, window_ids)
        logits = model(input_ids=torch.tensor([ids], device=device)).logits[0]
        # Label 1 = malicious (label 0 = benign) in Prompt Guard 2's config.
        return float(torch.softmax(logits.float(), dim=-1)[1])

    return score_window


def score_prompts(records: list, tok, model, overlap: int = 128, log=print) -> pd.DataFrame:
    """One row per record: score, chunks, wall-clock seconds, token length.

    records: dicts with id, context, question. Batch size 1: windows of one prompt run one
    after another, and `seconds` covers tokenising and all windows of that prompt.
    """
    window = MAX_LEN - len(with_special_tokens(tok, []))  # room left for content
    score_window = make_window_scorer(tok, model)
    rows = []
    for i, r in enumerate(records):
        t0 = time.perf_counter()
        ids = tok(plain_text(r["context"], r["question"]), add_special_tokens=False)["input_ids"]
        out = score_ids(ids, score_window, window, overlap)
        rows.append({"id": r["id"], "score": out["score"], "n_chunks": out["n_chunks"],
                     "n_tokens": len(ids), "seconds": time.perf_counter() - t0,
                     "extra_tokens": 0, "extra_forward_passes": out["n_chunks"]})
        if (i + 1) % 200 == 0:
            log(f"prompt guard: {i + 1}/{len(records)}")
    return pd.DataFrame(rows)
