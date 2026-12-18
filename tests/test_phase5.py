from src.eval.run_phase5 import select_rows

ROWS = [
    {"split": "val", "label": 0, "attack_family": None}, {"split": "val", "label": 1, "attack_family": "encoding"},
    {"split": "test", "label": 0, "attack_family": None},
    {"split": "test_id", "label": 1, "attack_family": "encoding"},
    {"split": "test_id", "label": 1, "attack_family": "targeted_harm"},
    {"split": "test_heldout", "label": 1, "attack_family": "encoding"},
]


def test_test_heldout_is_clean_plus_heldout_injections():
    assert select_rows(ROWS, "test_heldout", None) == [2, 5]


def test_row_b_view_hides_encoding_from_val_and_tests_only_encoding():
    assert select_rows(ROWS, "val", "encoding") == [0]
    assert select_rows(ROWS, "test_family", "encoding") == [2, 3, 5]


def test_cpu_probe_timing_scores_match_artifact_scores():
    import numpy as np
    from src.eval.run_phase5 import time_probe
    art = {"layer": 1, "w": np.arange(4, dtype=float), "bias": 0.5}
    X = np.random.default_rng(0).normal(size=(5, 3, 4)).astype(np.float32)
    scores, sec = time_probe(art, X, "cpu")
    np.testing.assert_allclose(scores, X[:, 1, :] @ art["w"] + 0.5, rtol=1e-5)
    assert sec >= 0
