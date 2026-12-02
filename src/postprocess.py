"""Re-scoring of ranked candidate lists from the structure of the data (no labels are used).

Train-gold penalty: the 20,000 training instances all have different gold items, so a test instance is less likely to
be about one of them. Their scores are lowered by `penalty` in per-query z-score units (np.inf removes them).
The TA left this choice to the students and noted that a training gold item can still be a test answer.
"""
import numpy as np


def zscore_rows(x):
    x = np.asarray(x, np.float64)
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def penalize(z, cand_idx, mask, penalty):
    """Subtract penalty from the z-scores of candidates with mask[item] True (penalty=np.inf drops them)."""
    if not penalty:
        return z
    return np.where(mask[cand_idx], z - penalty, z)


def resort(cand_idx, z):
    order = np.argsort(-z, axis=1, kind="stable")
    return np.take_along_axis(cand_idx, order, 1), np.take_along_axis(z, order, 1)


def rescore(cand_idx, score, train_gold_mask=None, penalty=0.0):
    """Re-ranked (cand_idx, z): per-query z-score, then the optional train-gold penalty. Without it the order is kept."""
    z = zscore_rows(score)
    if train_gold_mask is not None:
        z = penalize(z, cand_idx, train_gold_mask, penalty)
    return resort(cand_idx, z)
