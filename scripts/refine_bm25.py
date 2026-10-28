"""Second BM25 tuning round (log query tf): wider k1/b, per-field b, field weights, review-side IDF.

Tunes on dev only; the 16,000 non-dev train instances stay untouched as a check for dev overfitting.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bm25 import FieldBM25, top_k  # noqa: E402
from src.data import CATALOG_FIELDS, load_all, load_split  # noqa: E402
from src.evaluate import metrics  # noqa: E402
from src.text import Tokenizer  # noqa: E402
from src.utils import set_seed  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_bm25 import Logger, combine, concat_tokens, evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split", default="splits/split_seed42.json")
    ap.add_argument("--log", default="outputs/bm25_refine.tsv")
    ap.add_argument("--out_config", default="configs/bm25.json")
    args = ap.parse_args()
    set_seed()

    catalog, train, test = load_all(args.data_dir)
    train_part, dev = load_split(train, args.split)
    item_index = {c["item_id"]: i for i, c in enumerate(catalog)}
    gold = np.array([item_index[x["item_id"]] for x in dev])
    log = Logger(args.log)

    tok = Tokenizer(stem=True)
    index = FieldBM25({f: [tok(c[f]) for c in catalog] for f in CATALOG_FIELDS})
    dev_tokens = [concat_tokens(x, tok) for x in dev]
    q = index.query_matrix(dev_tokens, "log")
    k1 = 1.2
    b = {f: 0.9 for f in CATALOG_FIELDS}
    w = {"title": 3, "store": 0.5, "features": 1, "description": 0.5}

    def run(stage, config, k1_, b_, w_, q_=q):
        index.set_params(k1_, b_)
        m = evaluate(index.scores(q_, w_), gold)
        log.log(stage, config, m)
        return m["R@10"]

    # A: shared k1 / b, wider grid
    best = (-1, None)
    for k1_, b_ in itertools.product((0.6, 0.9, 1.2, 1.6, 2.0, 3.0), (0.75, 0.9, 1.0)):
        r = run("A_k1b", f"k1={k1_} b={b_}", k1_, b_, w)
        best = max(best, (r, (k1_, b_)), key=lambda t: t[0])
    k1, b_shared = best[1]
    b = {f: b_shared for f in CATALOG_FIELDS}

    # B: per-field b, one field at a time (coordinate ascent)
    for f in CATALOG_FIELDS:
        best = (-1, None)
        for bf in (0.3, 0.5, 0.75, 0.9, 1.0):
            r = run("B_field_b", f"{f}.b={bf} b={b}", k1, {**b, f: bf}, w)
            best = max(best, (r, bf), key=lambda t: t[0])
        b[f] = best[1]

    # C: field weights on cached per-field scores
    index.set_params(k1, b)
    fs = index.field_scores(q)
    best = (-1, None)
    for wt, ws, wf, wd in itertools.product((2, 3, 4, 5, 6), (0.25, 0.5, 1), (0.5, 1, 1.5), (0, 0.25, 0.5, 1)):
        w_ = {"title": wt, "store": ws, "features": wf, "description": wd}
        m = evaluate(combine(fs, w_), gold)
        log.log("C_weights", f"k1={k1} b={b} w={w_}", m)
        best = max(best, (m["R@10"], w_), key=lambda t: t[0])
    w = best[1]
    del fs

    # D: review-side IDF on query terms (df over all train + test instances; test reviews are allowed)
    all_tokens = [concat_tokens(x, tok) for x in train + test]
    best = (-1, 0.0)
    for alpha in (0.0, 0.25, 0.5, 1.0):
        tw = index.review_idf(all_tokens, alpha) if alpha else None
        r = run("D_review_idf", f"alpha={alpha}", k1, b, w, index.query_matrix(dev_tokens, "log", tw))
        best = max(best, (r, alpha), key=lambda t: t[0])
    alpha = best[1]

    cfg = {"stem": True, "k1": k1, "b": b, "field_weights": w, "tf_mode": "log",
           "review_idf_alpha": alpha, "agg": "concat"}
    Path(args.out_config).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_config).write_text(json.dumps(cfg, indent=2))
    print("best config:", cfg)

    # Overfitting check on the 16,000 instances never used for tuning
    tw = index.review_idf(all_tokens, alpha) if alpha else None
    index.set_params(k1, b)
    part_gold = np.array([item_index[x["item_id"]] for x in train_part])
    ranked = []
    for s in range(0, len(train_part), 1000):
        qq = index.query_matrix([concat_tokens(x, tok) for x in train_part[s:s + 1000]], "log", tw)
        ranked.append(top_k(index.scores(qq, w), 100))
    log.log("check", "train16k (untuned) with best config", metrics(np.concatenate(ranked), part_gold))


if __name__ == "__main__":
    main()
