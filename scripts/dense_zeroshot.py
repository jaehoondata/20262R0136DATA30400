"""Zero-shot dense retrieval on dev: encoders x catalog fields x ways of using the five reviews, plus BM25 hybrids.

Embeddings are cached under outputs/dense/<model>/. A 4,000-instance subset of the non-dev train split ("check")
is evaluated too: nothing here is trained, so it is a clean second set for spotting dev overfitting.
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bm25 import top_k  # noqa: E402
from src.data import load_all, load_split  # noqa: E402
from src.dense import Encoder, clean, doc_text  # noqa: E402
from src.evaluate import format_metrics, metrics  # noqa: E402
from src.fusion import dense_rank, fuse  # noqa: E402
from src.utils import SEED, set_seed  # noqa: E402

FIELD_SETS = {"tsf": ("title", "store", "features"), "tsfd": ("title", "store", "features", "description")}


def cached(path, fn):
    path = Path(path)
    if path.exists():
        return np.load(path)
    arr = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


def per_review_rank(r, d, agg, k=200, chunk=200):
    """r: (n, 5, dim) review embeddings; aggregate the five similarity vectors by sum or max."""
    idx = []
    for s in range(0, len(r), chunk):
        sc = np.einsum("nrh,dh->nrd", r[s:s + chunk], d)
        sc = sc.sum(1) if agg == "sum" else sc.max(1)
        idx.append(top_k(sc, k))
    return np.concatenate(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split", default="splits/split_seed42.json")
    ap.add_argument("--models", default="intfloat/e5-base-v2,facebook/contriever-msmarco,"
                                        "sentence-transformers/msmarco-distilbert-base-tas-b")
    ap.add_argument("--bm25_dir", default="outputs/bm25")
    ap.add_argument("--out_dir", default="outputs/dense")
    ap.add_argument("--log", default="outputs/dense_zeroshot.tsv")
    args = ap.parse_args()
    set_seed()

    catalog, train, _ = load_all(args.data_dir)
    train_part, dev = load_split(train, args.split)
    check = random.Random(SEED).sample(train_part, 4000)
    item_index = {c["item_id"]: i for i, c in enumerate(catalog)}
    sets = {"dev": dev, "check": check}
    gold = {s: np.array([item_index[x["item_id"]] for x in xs]) for s, xs in sets.items()}

    bm = np.load(Path(args.bm25_dir) / "candidates_train.npz")
    pos = {q: i for i, q in enumerate(bm["query_ids"])}
    bm25 = {s: (bm["cand_idx"][[pos[x["query_id"]] for x in xs]], bm["cand_score"][[pos[x["query_id"]] for x in xs]])
            for s, xs in sets.items()}

    log = open(args.log, "w")
    log.write("model\tdocs\tquery\tset\tR@1\tR@10\tR@100\tMRR@100\n")

    def report(model, docs, query, s, ranked):
        m = metrics(ranked, gold[s])
        print(f"{model:40s} {docs:5s} {query:28s} {s:5s} {format_metrics(m)}", flush=True)
        log.write(f"{model}\t{docs}\t{query}\t{s}\t" + "\t".join(f"{v:.4f}" for v in m.values()) + "\n")
        log.flush()

    for s in sets:
        report("bm25", "-", "concat", s, bm25[s][0])

    for name in args.models.split(","):
        short = name.split("/")[-1]
        enc = Encoder(name, max_length=256)
        cache = Path(args.out_dir) / short
        for docs, fields in FIELD_SETS.items():
            d = cached(cache / f"catalog_{docs}.npy",
                       lambda: enc.encode([doc_text(c, fields) for c in catalog], "doc", batch_size=128))
            for s, xs in sets.items():
                enc.max_length = 512
                qc = cached(cache / f"{s}_concat.npy",
                            lambda: enc.encode([" ".join(clean(r["text"]) for r in x["reviews"]) for x in xs], "query",
                                               batch_size=32))
                enc.max_length = 256
                qr = cached(cache / f"{s}_reviews.npy",
                            lambda: enc.encode([clean(r["text"]) for x in xs for r in x["reviews"]], "query",
                                               batch_size=128)).reshape(len(xs), 5, -1)
                qm = qr.mean(1)
                qm /= np.linalg.norm(qm, axis=1, keepdims=True)

                concat = dense_rank(qc, d)
                mean = dense_rank(qm, d)
                report(short, docs, "concat", s, concat[0])
                report(short, docs, "mean-of-review-embeddings", s, mean[0])
                report(short, docs, "per-review sim sum", s, per_review_rank(qr, d, "sum"))
                report(short, docs, "per-review sim max", s, per_review_rank(qr, d, "max"))
                for q_name, dl in (("concat", concat), ("mean", mean)):
                    report(short, docs, f"hybrid RRF bm25+{q_name}", s, fuse([bm25[s], dl], mode="rrf")[0])
                    for w in (0.5, 1.0, 2.0):
                        report(short, docs, f"hybrid z bm25+{w}*{q_name}", s,
                               fuse([bm25[s], dl], weights=[1.0, w], mode="z")[0])
        del enc


if __name__ == "__main__":
    main()
