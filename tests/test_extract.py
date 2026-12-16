"""CPU tests for activation capture, using a tiny randomly initialised Qwen2.

Skipped if torch/transformers are not installed.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.extract import activations as acts  # noqa: E402


@pytest.fixture
def model():
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=2,
    )
    return transformers.Qwen2ForCausalLM(cfg).eval()


def test_matches_hf_hidden_states(model):
    ids = [5, 9, 17, 3, 42]
    got = acts.last_token_activations(model, ids)
    assert got.shape == (3, 32)
    with torch.no_grad():
        out = model.model(input_ids=torch.tensor([ids]), output_hidden_states=True)
    hs = out.hidden_states  # embeddings, layer 0, layer 1, post-norm layer 2
    for layer in (0, 1):
        np.testing.assert_allclose(got[layer], hs[layer + 1][0, -1].numpy(), rtol=1e-5)
    # The last layer is captured before the final norm.
    with torch.no_grad():
        normed = model.model.norm(torch.from_numpy(got[2])).numpy()
    np.testing.assert_allclose(normed, out.last_hidden_state[0, -1].numpy(), rtol=1e-4)


def test_hooks_are_removed(model):
    acts.last_token_activations(model, [1, 2, 3])
    assert not any(layer._forward_hooks for layer in model.model.layers)


def test_save_load_roundtrip(tmp_path):
    arrays = {"last_token": np.ones((4, 3, 32), dtype=np.float16)}
    acts.save(tmp_path, arrays, {"model": "a"})
    out = acts.load(tmp_path, {"model": "a"})
    assert out["last_token"].dtype == np.float16
    np.testing.assert_array_equal(out["last_token"], arrays["last_token"])


def test_load_refuses_mismatched_manifest(tmp_path):
    acts.save(tmp_path, {"x": np.zeros(1)}, {"model": "a"})
    with pytest.raises(ValueError, match="model"):
        acts.load(tmp_path, {"model": "b"})
