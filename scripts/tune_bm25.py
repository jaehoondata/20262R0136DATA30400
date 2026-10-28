"""Stage-wise BM25 tuning on the dev split; every configuration is logged to outputs/bm25_tuning.tsv."""
import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bm25 import FieldBM25, top_k  # noqa: E402
from src.data import CATALOG_FIELDS, load_all, load_split  # noqa: E402
from src.evaluate import format_metrics, metrics  # noqa: E402
from src.text import Tokenizer  # noqa: E402
from src.utils import set_seed  # noqa: E402


def concat_tokens(instance, tok):
    return [t for r in instance["reviews"] for t in tok(r["text"])]


def combine(field_scores, weights):
    total = None
    for f, w in weights.items():
        if w:
            total = field_scores[f] * w if total is None else total + field_scores[f] * w
    return total


class Logger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.path.open("w")
        self.f.write("stage\tconfig\tR@1\tR@10\tR@100\tMRR@100\n")

    def log(self, stage, config, m):
        print(f"[{stage}] {config}  {format_metrics(m)}", flush=True)
        self.f.write(f"{stage}\t{config}\t" + "\t".join(f"{v:.4f}" for v in m.values()) + "\n")
        self.f.flush()


def evaluate(scores, gold_idx):
    ranked = top_k(scores, 100)
    return metrics(ranked, gold_idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split", default="splits/split_seed42.json")
    ap.add_argument("--log", default="outputs/bm25_tuning.tsv")
    args = ap.parse_args()
    set_seed()

    catalog, train, _ = load_all(args.data_dir)
    _, dev = load_split(train, args.split)
    item_index = {c["item_id"]: i for i, c in enumerate(catalog)}
    gold = np.array([item_index[x["item_id"]] for x in dev])
    log = Logger(args.log)

    # Stage 1: tokenizer (stemming) x which fields are indexed, default k1/b
    best = None
    for stem in (False, True):
        t0 = time.time()
        tok = Tokenizer(stem=stem)
        index = FieldBM25({f: [tok(c[f]) for c in catalog] for f in CATALOG_FIELDS})
        q = index.query_matrix([concat_tokens(x, tok) for x in dev])
        fs = index.field_scores(q)
        print(f"stem={stem}: index+score {time.time() - t0:.0f}s, vocab={len(index.vocab)}", flush=True)
        for name, w in [("title", {"title": 1}),
                        ("title+store", {"title": 1, "store": 1}),
                        ("title+store+features", {"title": 1, "store": 1, "features": 1}),
                        ("all", {f: 1 for f in CATALOG_FIELDS})]:
            m = evaluate(combine(fs, w), gold)
            log.log("1_fields", f"stem={stem} fields={name}", m)
            if best is None or m["R@10"] > best[0]:
                best = (m["R@10"], stem)
        del fs
    stem = best[1]
    tok = Tokenizer(stem=stem)
    index = FieldBM25({f: [tok(c[f]) for c in catalog] for f in CATALOG_FIELDS})
    dev_tokens = [concat_tokens(x, tok) for x in dev]
    q = index.query_matrix(dev_tokens)
    uniform = {f: 1 for f in CATALOG_FIELDS}

    # Stage 2: shared k1 / b
    best = None
    for k1, b in itertools.product((0.6, 0.9, 1.2, 1.6, 2.0), (0.3, 0.5, 0.75, 0.9)):
        index.set_params(k1, b)
        m = evaluate(index.scores(q, uniform), gold)
        log.log("2_k1b", f"stem={stem} k1={k1} b={b}", m)
        if best is None or m["R@10"] > best[0]:
            best = (m["R@10"], k1, b)
    _, k1, b = best
    index.set_params(k1, b)
    fs = index.field_scores(q)

    # Stage 3: field weights
    best = None
    for wt, ws, wf, wd in itertools.product((1, 2, 3), (0, 0.5, 1, 2), (0, 0.5, 1), (0, 0.5, 1)):
        w = {"title": wt, "store": ws, "features": wf, "description": wd}
        m = evaluate(combine(fs, w), gold)
        log.log("3_weights", f"k1={k1} b={b} w={w}", m)
        if best is None or m["R@10"] > best[0]:
            best = (m["R@10"], w)
    weights = best[1]
    del fs

    # Stage 4: query term-frequency transform
    best = None
    for tf_mode in ("raw", "log", "binary"):
        m = evaluate(index.scores(index.query_matrix(dev_tokens, tf_mode), weights), gold)
        log.log("4_qtf", f"tf={tf_mode}", m)
        if best is None or m["R@10"] > best[0]:
            best = (m["R@10"], tf_mode)
    tf_mode = best[1]

    # Stage 5: score each review separately, then aggregate the five score vectors (chunked for memory)
    ranked = {"sum(max-normalized)": [], "max(max-normalized)": [], "RRF(k=60, top1000)": []}
    chunk = 200
    for start in range(0, len(dev), chunk):
        part = dev[start:start + chunk]
        review_tokens = [tok(r["text"]) for x in part for r in x["reviews"]]
        s = index.scores(index.query_matrix(review_tokens, tf_mode), weights)
        s_norm = (s / np.maximum(s.max(axis=1, keepdims=True), 1e-9)).reshape(len(part), 5, -1)
        ranked["sum(max-normalized)"].append(top_k(s_norm.sum(axis=1), 100))
        ranked["max(max-normalized)"].append(top_k(s_norm.max(axis=1), 100))
        top = top_k(s, 1000)
        rrf = np.zeros((len(part) * 5, s.shape[1]), np.float32)
        np.put_along_axis(rrf, top, 1.0 / (60 + np.arange(1, 1001, dtype=np.float32)), axis=1)
        ranked["RRF(k=60, top1000)"].append(top_k(rrf.reshape(len(part), 5, -1).sum(axis=1), 100))
    for name, r in ranked.items():
        log.log("5_agg", f"per_review {name}", metrics(np.concatenate(r), gold))
    print(f"\nbest concat config: stem={stem} k1={k1} b={b} weights={weights} tf={tf_mode}")


if __name__ == "__main__":
    main()
