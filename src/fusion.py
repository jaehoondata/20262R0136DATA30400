import numpy as np

from .bm25 import top_k


def dense_rank(q, d, k=200, chunk=1000):
    """Top-k catalog indices and inner-product scores for query embeddings q against doc embeddings d."""
    idx, val = [], []
    for s in range(0, len(q), chunk):
        sc = q[s:s + chunk] @ d.T
        t = top_k(sc, k)
        idx.append(t)
        val.append(np.take_along_axis(sc, t, axis=1))
    return np.concatenate(idx), np.concatenate(val)


def fuse(lists, weights=None, mode="z", k=200, rrf_k=60):
    """Fuse ranked lists [(idx, score), ...] per query.

    mode="z": weighted sum of per-query z-scores; a candidate missing from a list gets that list's lowest z-score.
    mode="rrf": weighted reciprocal rank fusion; a missing candidate gets nothing from that list.
    Returns (idx, fused_score), each (n_queries, k).
    """
    n = len(lists[0][0])
    weights = weights or [1.0] * len(lists)
    out_idx = np.zeros((n, k), np.int64)
    out_val = np.full((n, k), -np.inf, np.float32)
    for i in range(n):
        per_list = []
        for (idx, val), w in zip(lists, weights):
            if mode == "rrf":
                per_list.append(({int(j): w / (rrf_k + r + 1) for r, j in enumerate(idx[i])}, 0.0))
            else:
                z = (val[i] - val[i].mean()) / (val[i].std() + 1e-9)
                per_list.append(({int(j): w * float(s) for j, s in zip(idx[i], z)}, w * float(z.min())))
        union = set().union(*(c for c, _ in per_list))
        acc = {j: sum(c.get(j, default) for c, default in per_list) for j in union}
        ranked = sorted(acc, key=acc.get, reverse=True)[:k]
        out_idx[i, :len(ranked)] = ranked
        out_val[i, :len(ranked)] = [acc[j] for j in ranked]
    return out_idx, out_val
