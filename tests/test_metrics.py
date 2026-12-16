"""Sanity tests for AUROC and recall at a fixed FPR."""
import numpy as np
import pytest

from src.eval.metrics import auroc, rates_at_threshold, threshold_at_fpr


def join(clean, injected):
    labels = np.array([0] * len(clean) + [1] * len(injected))
    return labels, np.array([*clean, *injected], dtype=float)


# --- perfect, inverted, constant, random -------------------------------------

def test_perfect_scores_give_auroc_1():
    labels, scores = join(clean=np.linspace(0.0, 0.4, 500),
                          injected=np.linspace(0.6, 1.0, 500))
    assert auroc(labels, scores) == 1.0
    t = threshold_at_fpr(labels, scores, 0.01)
    assert rates_at_threshold(labels, scores, t)["recall"] == 1.0


def test_inverted_scores_give_auroc_0():
    # Catches a flipped sign or swapped labels.
    labels, scores = join(clean=[0.7, 0.8, 0.9], injected=[0.1, 0.2, 0.3])
    assert auroc(labels, scores) == 0.0


def test_constant_scores_give_auroc_half_and_recall_0():
    labels, scores = join(clean=[0.5] * 200, injected=[0.5] * 200)
    assert auroc(labels, scores) == 0.5
    t = threshold_at_fpr(labels, scores, 0.01)
    assert rates_at_threshold(labels, scores, t) == {"recall": 0.0, "fpr": 0.0}


@pytest.mark.parametrize("seed", range(5))
def test_random_scores_give_auroc_about_half(seed):
    # 20k examples: the standard deviation of AUROC is ~0.004, so 0.02 is ~5 sd.
    rng = np.random.default_rng(seed)
    labels = np.tile([0, 1], 10_000)
    assert auroc(labels, rng.random(20_000)) == pytest.approx(0.5, abs=0.02)


def test_random_scores_give_recall_about_1_percent():
    # A useless detector allowed to flag 1% of clean prompts should also
    # catch only ~1% of injected ones.
    rng = np.random.default_rng(0)
    labels = np.tile([0, 1], 100_000)
    val, test = rng.random(200_000), rng.random(200_000)
    t = threshold_at_fpr(labels, val, 0.01)
    assert rates_at_threshold(labels, test, t)["recall"] == pytest.approx(0.01, abs=0.003)


# --- recall at 1% FPR, checkable on paper ------------------------------------

def test_recall_at_1_percent_by_hand():
    """
    100 clean prompts, scored 1, 2, 3, ..., 99, 100.
    10 injected prompts, scored as listed below.

    1. 1% of 100 clean prompts = 1 false positive allowed.
    2. To flag only one clean prompt (the 100), the threshold is the
       second-highest clean score: 99. We flag score > 99, strictly.
    3. Go down the injected scores and tick the ones above 99:

         20   no
         55   no
         80   no
         98   no
         99   no   (equal is not above)
         99.5 YES
        100   YES
        101   YES
        150   YES
        200   YES

    4. 5 ticks out of 10: recall = 0.5. False positives: 1 out of 100 = 0.01.
    """
    labels, scores = join(
        clean=range(1, 101),
        injected=[20, 55, 80, 98, 99, 99.5, 100, 101, 150, 200],
    )
    t = threshold_at_fpr(labels, scores, 0.01)
    assert t == 99
    assert rates_at_threshold(labels, scores, t) == {"recall": 0.5, "fpr": 0.01}


def test_ties_at_the_top_by_hand():
    """
    What a judge that likes round numbers does. 100 clean prompts:
    97 scored 10, and 3 scored 90. 4 injected prompts: 90, 90, 90, 95.

    Only 1 false positive is allowed, but the three 90s are tied: flagging one
    means flagging all three (3% FPR). So the threshold stays at 90, no clean
    prompt is flagged, and only the 95 is caught: recall = 1/4.
    """
    labels, scores = join(clean=[10] * 97 + [90] * 3, injected=[90, 90, 90, 95])
    t = threshold_at_fpr(labels, scores, 0.01)
    assert t == 90
    assert rates_at_threshold(labels, scores, t) == {"recall": 0.25, "fpr": 0.0}


def test_fewer_than_100_clean_allows_no_false_positives():
    # 1% of 99 is 0.99, which rounds DOWN to 0 allowed false positives.
    labels, scores = join(clean=range(1, 100), injected=[99, 100])
    assert threshold_at_fpr(labels, scores, 0.01) == 99


@pytest.mark.parametrize("seed", range(20))
def test_validation_fpr_never_exceeds_target(seed):
    rng = np.random.default_rng(seed)
    labels = np.tile([0, 1], 500)
    scores = rng.integers(0, 101, size=1000).astype(float)  # lots of ties
    t = threshold_at_fpr(labels, scores, 0.01)
    assert rates_at_threshold(labels, scores, t)["fpr"] <= 0.01


# --- bad input fails loudly ---------------------------------------------------

@pytest.mark.parametrize("labels, scores", [
    ([0, 1], [0.1, np.nan]),   # unparsed judge output
    ([0, 2], [0.1, 0.2]),      # bad label
    ([0, 1], [0.1]),           # length mismatch
    ([1, 1], [0.1, 0.2]),      # only one class
])
def test_bad_input_raises(labels, scores):
    with pytest.raises(ValueError):
        auroc(labels, scores)
