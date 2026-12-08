"""Dual softmax (hubness correction) over the pool of test queries.

A query's score for an item becomes log softmax over the query's candidates + log softmax over the queries whose
top-k lists contain that item, so an item ranked high by many queries is pushed down where it fits less well.
Only the model scores of the queries are used (no labels, no review text). The TA confirmed on 2026-12-08 that this
normalisation is allowed.
"""
import numpy as np


def _logsumexp_rows(z):
    m = z.max(1, keepdims=True)
    return m + np.log(np.exp(z - m).sum(1, keepdims=True))


def dual_softmax(cand_idx, z, temperature, n_items):
    """Row log-softmax + item-wise log-softmax (over all queries in the pool) of z / temperature; -inf entries stay out."""
    z = z / temperature
    row = z - _logsumexp_rows(z)
    flat_i, flat_z = cand_idx.ravel(), z.ravel()
    m = np.full(n_items, -np.inf)
    np.maximum.at(m, flat_i, flat_z)
    finite = np.isfinite(flat_z)
    s = np.zeros(n_items)
    np.add.at(s, flat_i[finite], np.exp(flat_z[finite] - m[flat_i[finite]]))
    with np.errstate(invalid="ignore"):  # dropped (-inf) entries give inf - inf here; np.where discards them
        col = np.where(finite, flat_z - (m[flat_i] + np.log(np.maximum(s[flat_i], 1e-300))), -np.inf)
    return row + col.reshape(cand_idx.shape)
