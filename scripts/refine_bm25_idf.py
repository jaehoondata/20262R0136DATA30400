"""Third BM25 tuning round: wider review-IDF alpha, then k1/b and field weights re-tuned under it.

Starts from configs/bm25.json (output of refine_bm25.py) and overwrites it with the result.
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
    ap.add_argument("--config", default="configs/bm25.json")
    ap.add_argument("--log", default="outputs/bm25_refine_idf.tsv")
    args = ap.parse_args()
    set_seed()

    cfg = json.loads(Path(args.config).read_text())
    catalog, train, test = load_all(args.data_dir)
    train_part, dev = load_split(train, args.split)
    item_index = {c["item_id"]: i for i, c in enumerate(catalog)}
    gold = np.array([item_index[x["item_id"]] for x in dev])
    log = Logger(args.log)

    tok = Tokenizer(stem=True)
    index = FieldBM25({f: [tok(c[f]) for c in catalog] for f in CATALOG_FIELDS}, cfg["k1"], cfg["b"])
    dev_tokens = [concat_tokens(x, tok) for x in dev]
    all_tokens = [concat_tokens(x, tok) for x in train + test]
    k1, b, w = cfg["k1"], cfg["b"], cfg["field_weights"]

    # E: review-IDF exponent beyond 1.0
    best = (-1, None)
    for alpha in (1.0, 1.5, 2.0, 3.0):
        q = index.query_matrix(dev_tokens, "log", index.review_idf(all_tokens, alpha))
        m = evaluate(index.scores(q, w), gold)
        log.log("E_alpha", f"alpha={alpha}", m)
        best = max(best, (m["R@10"], alpha), key=lambda t: t[0])
    alpha = best[1]
    q = index.query_matrix(dev_tokens, "log", index.review_idf(all_tokens, alpha))

    # F: k1 and the b of title/features/description (store keeps its own b)
    best = (-1, None)
    for k1_, b_ in itertools.product((0.9, 1.2, 1.6, 2.0, 3.0), (0.8, 0.9, 1.0)):
        b_all = {**{f: b_ for f in ("title", "features", "description")}, "store": b["store"]}
        index.set_params(k1_, b_all)
        m = evaluate(index.scores(q, w), gold)
        log.log("F_k1b", f"alpha={alpha} k1={k1_} b={b_all}", m)
        best = max(best, (m["R@10"], (k1_, b_all)), key=lambda t: t[0])
    k1, b = best[1]

    # G: field weights
    index.set_params(k1, b)
    fs = index.field_scores(q)
    best = (-1, None)
    for wt, ws, wf, wd in itertools.product((2, 3, 4, 5, 6), (0.5, 1, 1.5), (1, 1.5, 2), (0, 0.25, 0.5)):
        w_ = {"title": wt, "store": ws, "features": wf, "description": wd}
        m = evaluate(combine(fs, w_), gold)
        log.log("G_weights", f"alpha={alpha} k1={k1} w={w_}", m)
        best = max(best, (m["R@10"], w_), key=lambda t: t[0])
    w = best[1]
    del fs

    cfg.update({"k1": k1, "b": b, "field_weights": w, "review_idf_alpha": alpha})
    Path(args.config).write_text(json.dumps(cfg, indent=2))
    print("best config:", cfg)

    tw = index.review_idf(all_tokens, alpha)
    part_gold = np.array([item_index[x["item_id"]] for x in train_part])
    ranked = []
    for s in range(0, len(train_part), 1000):
        qq = index.query_matrix([concat_tokens(x, tok) for x in train_part[s:s + 1000]], "log", tw)
        ranked.append(top_k(index.scores(qq, w), 100))
    log.log("check", "train16k (untuned) with best config", metrics(np.concatenate(ranked), part_gold))


if __name__ == "__main__":
    main()
