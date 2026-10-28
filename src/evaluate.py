import numpy as np


def gold_ranks(ranked_ids, gold_ids):
    """1-based rank of each gold id in its ranked list, or 0 if it is missing."""
    ranks = np.zeros(len(gold_ids), dtype=np.int64)
    for i, (ranked, gold) in enumerate(zip(ranked_ids, gold_ids)):
        hits = np.flatnonzero(np.asarray(ranked) == gold)
        if hits.size:
            ranks[i] = hits[0] + 1
    return ranks


def metrics(ranked_ids, gold_ids, ks=(1, 10, 100)):
    ranks = gold_ranks(ranked_ids, gold_ids)
    found = ranks > 0
    out = {f"R@{k}": float(np.mean(found & (ranks <= k))) for k in ks}
    out["MRR@100"] = float(np.mean(np.where(found & (ranks <= 100), 1.0 / np.maximum(ranks, 1), 0.0)))
    return out


def format_metrics(m):
    return "  ".join(f"{k}={v:.4f}" for k, v in m.items())
