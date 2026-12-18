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
