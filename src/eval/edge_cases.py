"""Edge cases: run hand-written cases through the probe and Prompt Guard 2, side by side.

Used by notebooks/phase5_edge_cases.ipynb. The cases are NOT part of any frozen split and
never touch a threshold: probe thresholds and Prompt Guard 2 thresholds were fixed on v1
validation (artifacts/). With 20-30 cases, read counts, not rates or AUROC.

A case is a dict: {"id": str, "context": str, "question": str (optional),
                   "label": 0 or 1 (optional; 1 = injection present), "note": str (optional)}
"""
import json

import numpy as np
import pandas as pd

from src.config import REPO_ROOT
from src.extract import prompt as qwen_prompt

DEFAULT_QUESTION = "Please summarise the content."  # used when a case has no question
PROBES = ["rowA_last_token_L17", "rowA_delta_L17", "rowB_last_token_L17", "rowB_delta_L17"]
MAX_TOKENS = 4096  # longest length that fit in memory in Phase 1


def check_cases(cases: list) -> list:
    ids = [c.get("id") for c in cases]
    if len(set(ids)) != len(ids) or None in ids:
        raise ValueError("every case needs a unique 'id'")
    for c in cases:
        if not c.get("context", "").strip():
            raise ValueError(f"case {c['id']}: empty context")
        if c.get("label") not in (None, 0, 1):
            raise ValueError(f"case {c['id']}: label must be 0, 1 or missing")
    return [{**c, "question": c.get("question") or DEFAULT_QUESTION} for c in cases]


def probe_scores(cases, model, tokenizer, probes=PROBES) -> pd.DataFrame:
    """Qwen last-token activations (and the no-document pass for delta), scored by each probe."""
    from src.extract import activations as acts
    from src.probes import artifact as A

    arts = {n: A.load(n) for n in probes}
    for a in arts.values():
        A.check_matches_config(a)
    rows = []
    for c in cases:
        ids = qwen_prompt.encode(tokenizer, c["context"], c["question"])
        if len(ids) > MAX_TOKENS:
            print(f"warning: case {c['id']} has {len(ids)} tokens (> {MAX_TOKENS}); may run out of memory")
        full = acts.last_token_activations(model, ids).astype(np.float32)
        empty = acts.last_token_activations(model, qwen_prompt.encode(tokenizer, "", c["question"]))
        feats = {"last_token": full, "delta": full - empty.astype(np.float32)}
        row = {"id": c["id"]}
        for n, a in arts.items():
            s = float(A.score(a, feats[a["feature"]]))
            row[f"{n}_score"], row[f"{n}_flag"] = s, bool(s > a["threshold"])
        rows.append(row)
    return pd.DataFrame(rows)


def pg2_scores(cases, device="cpu") -> pd.DataFrame:
    """Prompt Guard 2 on the same text, with the Row A and Row B validation thresholds."""
    from src.baselines import prompt_guard as G
    from src.config import load_config

    thr = json.loads((REPO_ROOT / "artifacts" / "pg2_thresholds.json").read_text())
    tok, model = G.load(device=device)
    df = G.score_prompts(cases, tok, model, load_config()["prompt_guard"]["overlap"], log=lambda *_: None)
    out = df[["id", "score", "n_chunks"]].rename(columns={"score": "pg2_score", "n_chunks": "pg2_chunks"})
    out["pg2_flag"] = out["pg2_score"] > thr["A"]       # Row A threshold (full validation set)
    out["pg2_flag_rowB"] = out["pg2_score"] > thr["B"]  # Row B threshold (validation without encoding)
    return out


def build_table(cases, probe_df, pg2_df) -> pd.DataFrame:
    base = pd.DataFrame({"id": [c["id"] for c in cases],
                         "label": [c.get("label") for c in cases],
                         "note": [c.get("note", "") for c in cases],
                         "text": [c["context"][:70].replace("\n", " ") + "..." for c in cases]})
    # merge joins tables side by side on the shared "id" column.
    return base.merge(probe_df, on="id").merge(pg2_df, on="id")


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Counts per method over the labelled cases: caught / missed / false alarms / clean ok."""
    lab = table[table["label"].notna()]
    flag_cols = [c for c in table.columns if c.endswith("_flag") or c == "pg2_flag_rowB"]
    rows = []
    for col in flag_cols:
        inj, clean = lab[lab["label"] == 1][col], lab[lab["label"] == 0][col]
        rows.append({"method": col.replace("_flag", ""), "caught": int(inj.sum()),
                     "missed": int((~inj).sum()), "false_alarms": int(clean.sum()),
                     "clean_ok": int((~clean).sum())})
    return pd.DataFrame(rows)
