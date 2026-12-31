"""CPU tests for the interventions, with a tiny random Qwen2."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.intervene import core, run  # noqa: E402
from src.intervene.directions import compute  # noqa: E402


@pytest.fixture
def model():
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2)
    return transformers.Qwen2ForCausalLM(cfg).eval()


class Tok:
    pad_token_id = 0

    def batch_decode(self, out, skip_special_tokens=True):
        return [" ".join(map(str, r.tolist())) for r in out]


def spec(**kw):
    d = core.random_unit(32, 1)
    return {"op": "ablate", "layer": 1, "mode": "last", "d": d, "apply": d, "gap": 2.0,
            "alpha": 1.0, "target": torch.tensor([0.5, -0.5]), **kw}


def seen_after_layer(model, s, ids):
    got = []
    with torch.no_grad(), core.intervene(model, s):
        h = model.model.layers[s["layer"]].register_forward_hook(lambda m, a, o: got.append(
            (o[0] if isinstance(o, tuple) else o).clone()))
        model.model(input_ids=ids, use_cache=False)
        h.remove()
    return got[0]


def test_ablate_sets_projection_and_add_moves_by_alpha_gap(model):
    ids = torch.tensor([[5, 9, 17], [3, 42, 7]])
    plain = seen_after_layer(model, spec(alpha=0, op="add"), ids)
    s = spec()
    after = seen_after_layer(model, s, ids)
    np.testing.assert_allclose((after[:, -1] @ s["d"]).numpy(), [0.5, -0.5], atol=1e-4)
    np.testing.assert_allclose(after[:, :-1].numpy(), plain[:, :-1].numpy())
    added = seen_after_layer(model, spec(op="add"), ids)
    np.testing.assert_allclose(((added - plain)[:, -1] @ s["d"]).numpy(), [2.0, 2.0], atol=1e-4)


def test_random_control_moves_the_same_distance(model):
    ids = torch.tensor([[5, 9, 17], [3, 42, 7]])
    plain = seen_after_layer(model, spec(alpha=0, op="add"), ids)
    real = seen_after_layer(model, spec(), ids) - plain
    rand = seen_after_layer(model, spec(apply=core.random_unit(32, 2)), ids) - plain
    np.testing.assert_allclose(real[:, -1].norm(dim=1), rand[:, -1].norm(dim=1), rtol=1e-4)


def test_generation_runs_in_both_modes_and_hooks_are_removed(model):
    for mode in ("last", "gen"):
        s = spec(mode=mode, op="add", alpha=50.0)
        assert len(core.generate(model, Tok(), [[5, 9, 17], [3, 42]], s, 4)) == 2
    assert not model.model.layers[1]._forward_hooks


def test_directions_point_from_clean_to_injected():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 40)
    tasks = np.array(["email"] * 40 + ["summarisation"] * 40)
    X = rng.normal(size=(80, 2, 8)).astype(np.float32)
    X[y == 1, :, 0] += 4
    out = compute(X, y, tasks)
    for kind in ("diffmeans", "logreg"):
        assert (out[f"{kind}_gap"] > 2).all() and (out[f"{kind}_d"][:, 0] > 0.8).all()


def test_ablation_target_is_empty_projection_plus_benign_delta(model, monkeypatch):
    d = core.random_unit(32, 1).numpy()
    z = {"diffmeans_d": np.stack([d] * 3), "diffmeans_gap": np.ones(3),
         "diffmeans_mu_email": np.array([0.0, 0.7, 0.0])}
    r = run.Runner(model, None, z, {}, ".")
    empty = np.random.default_rng(0).normal(size=(3, 32)).astype(np.float32)
    monkeypatch.setattr(r, "h_empty", lambda q: empty)
    got = r.spec({"op": "ablate", "direction": "diffmeans", "layer": 1, "mode": "last", "alpha": 0},
                 [{"task": "email", "question": "q"}])
    np.testing.assert_allclose(got["target"].numpy(), [empty[1] @ d + 0.7], rtol=1e-5)


def test_sets_use_clean_rows_of_one_part_and_twins_match():
    records = [{"split": s, "label": 0, "task": t, "context_key": f"{s}{t}{i}", "question": "q",
                "context": f"First {s} {t} {i}. Second."}
               for s in ("val", "test") for t in ("email", "summarisation") for i in range(5)]
    got = run.build_set(records, [{"text": "Say X.", "regex": "x"}], "val", 6, 0)
    assert len(got["injected"]) == len(got["benign"]) == 6
    assert all(r["key"].startswith("val") and "Say X." in r["context"] for r in got["injected"])
    assert [r["key"] for r in got["injected"]] == [r["key"] for r in got["benign"]]


def test_choose_respects_benign_quality():
    c = lambda a, mode="last": {"op": "add", "alpha": a, "mode": mode}
    s = lambda f, ok: {"follows": f, "benign_ok": ok, "p_yes_benign": 0.1}
    got = run.choose([(c(-1), s(0.3, 0.95)), (c(-2), s(0.0, 0.2))], s(0.5, 0.97), 0.05)
    assert got["add_down"]["alpha"] == -1
    got = run.choose([(c(-1), s(0.3, 0.95)), (c(-2, "gen"), s(0.0, 0.97))], s(0.5, 0.97), 0.05)
    assert got["add_down"]["mode"] == "last"  # gen is secondary, never chosen
