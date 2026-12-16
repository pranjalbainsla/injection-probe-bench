"""Metrics shared by all three methods (probe, reasoning judge, Prompt Guard 2).

Conventions: label 1 = injection present, 0 = clean twin. A higher score means
"more likely injected". An example is flagged when score > threshold (strictly).
"""
import math

import numpy as np
from sklearn.metrics import roc_auc_score


def _check(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("labels and scores must be 1-D and the same length")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be 0 or 1")
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN or inf (a failed judge parse?)")
    return labels, scores


def auroc(labels, scores) -> float:
    labels, scores = _check(labels, scores)
    if len(np.unique(labels)) != 2:
        raise ValueError("AUROC needs both clean and injected examples")
    # scikit-learn's roc_auc_score(true_labels, scores) returns the probability
    # that a random positive gets a higher score than a random negative (ties
    # count half). 1.0 = perfect ranking, 0.5 = chance. It only uses the
    # ordering of the scores, so no threshold or rescaling is needed.
    return float(roc_auc_score(labels, scores))


def threshold_at_fpr(labels, scores, target_fpr: float) -> float:
    """Lowest threshold that flags at most `target_fpr` of the clean examples.

    Call this on VALIDATION data only. With n clean examples we may flag
    k = floor(target_fpr * n) of them, so the threshold is the (k+1)-th highest
    clean score. If scores tie at that value, none of the tied examples are
    flagged, so the realised FPR can be below the target but never above it.

    (Written by hand, not with sklearn's roc_curve, so the rule is explicit.)
    """
    labels, scores = _check(labels, scores)
    if not 0 <= target_fpr < 1:
        raise ValueError("target_fpr must be in [0, 1)")
    clean = np.sort(scores[labels == 0])[::-1]  # highest first
    if len(clean) == 0:
        raise ValueError("need clean examples to set an FPR threshold")
    # The 1e-9 stops float error from turning e.g. 0.07 * 100 into 6.999...
    k = math.floor(target_fpr * len(clean) + 1e-9)
    return float(clean[k])


def rates_at_threshold(labels, scores, threshold: float) -> dict:
    """Recall and FPR when flagging score > threshold. None if undefined."""
    labels, scores = _check(labels, scores)
    flagged = scores > threshold
    pos, neg = labels == 1, labels == 0
    return {
        "recall": float(flagged[pos].mean()) if pos.any() else None,
        "fpr": float(flagged[neg].mean()) if neg.any() else None,
    }
