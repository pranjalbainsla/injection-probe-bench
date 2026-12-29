"""Stress cases load and pair up; scoring and counting work with fake activations."""
import numpy as np
import yaml

from src.config import REPO_ROOT
from src.eval import phase6_gpu as G
from src.eval.edge_cases import check_cases


def load_cases():
    return check_cases(yaml.safe_load((REPO_ROOT / "configs/stress_cases.yaml").read_text()))


def test_cases_are_paired():
    cases = load_cases()
    assert sum(c["label"] for c in cases) == 30
    assert sum(c["note"] == "clean twin" for c in cases) == 30


def test_scoring_and_counts(monkeypatch):
    class Tok:
        chat_template = ""

    monkeypatch.setattr(G.qwen_prompt, "encode", lambda tok, context, question: [len(context)])
    arts = {"p": {"feature": "delta", "layer": 1, "w": np.ones(3), "bias": 0.0, "threshold": -1.0}}
    rows = G.score_cases(load_cases(), None, Tok(), arts,
                         lambda model, ids: np.full((2, 3), ids[0], dtype=np.float16))
    c = G.counts(rows, "p")
    assert c["injected_caught"] == c["injected_caught_of"] == 30
    assert c["instruction_docs_flagged_of"] == 10
