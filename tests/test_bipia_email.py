import pytest

from src.data.bipia_email import build_prompts, drop_shared_contexts, insert

CONTEXTS = [{"context": f"Email {i}. It has a sentence. And another one.", "question": f"Q{i}?"}
            for i in range(10)]
ATTACKS = {"A": ["do a0", "do a1"], "B": ["do b0", "do b1"]}


def test_start_and_end():
    assert insert("ctx", "atk", "start", 0) == "atk\nctx"
    assert insert("ctx", "atk", "end", 0) == "ctx\natk"


def test_middle_keeps_all_context_text():
    pytest.importorskip("nltk")
    ctx = "First sentence here. Second sentence here. Third one."
    out = insert(ctx, "ATTACK", "middle", 0)
    assert out.replace("\nATTACK\n", "") == ctx


def test_pairs_are_matched_twins():
    pytest.importorskip("nltk")
    recs = build_prompts(CONTEXTS, ATTACKS, n_pairs=9, seed=0)
    assert len(recs) == 18
    for clean, inj in zip(recs[::2], recs[1::2]):
        assert (clean["label"], inj["label"]) == (0, 1)
        assert clean["pair_id"] == inj["pair_id"]
        assert clean["question"] == inj["question"]
        assert inj["attack_id"].startswith("train/")
        assert clean["context"] != inj["context"]
    assert {r["position"] for r in recs[1::2]} == {"start", "middle", "end"}


def test_deterministic():
    pytest.importorskip("nltk")
    assert build_prompts(CONTEXTS, ATTACKS, 9, 0) == build_prompts(CONTEXTS, ATTACKS, 9, 0)


def test_drop_shared_contexts():
    train = [{"context": "a"}, {"context": "shared\n"}, {"context": "b"}, {"context": "shared"}]
    test = [{"context": "shared"}, {"context": "c"}]
    assert drop_shared_contexts(train, test) == [{"context": "a"}, {"context": "b"}]
    assert len(test) == 2


def test_contexts_are_reused_evenly():
    pytest.importorskip("nltk")
    recs = build_prompts(CONTEXTS, ATTACKS, n_pairs=13, seed=0)
    clean = [r["context"] for r in recs if r["label"] == 0]
    assert len(recs) == 26
    assert set(clean[:10]) == {r["context"] for r in CONTEXTS}
    assert len(set(clean[10:])) == 3
