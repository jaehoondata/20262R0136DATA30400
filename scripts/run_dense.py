"""Dense retrieval and its BM25 hybrid for all train/test instances: candidates, metrics, Kaggle CSVs.

Requires outputs/bm25/candidates_{train,test}.npz from scripts/run_bm25.py. By default the model of
configs/dense.json (zero-shot Contriever) writes outputs/dense_<model>/ and outputs/hybrid/. With --model pointing
to a fine-tuned checkpoint (scripts/train_dense.py) and --name, it writes outputs/dense_<name>/ and
outputs/hybrid_<name>/ instead. Metrics of a checkpoint on the queries it was trained on are optimistic.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_all, load_split  # noqa: E402
from src.dense import Encoder, clean, doc_text  # noqa: E402
from src.evaluate import format_metrics, metrics  # noqa: E402
from src.fusion import dense_rank, fuse  # noqa: E402
from src.submission import write_submission  # noqa: E402
from src.utils import set_seed  # noqa: E402


def cached(path, fn):
    path = Path(path)
    if path.exists():
        return np.load(path)
    arr = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


def evaluate_and_save(out, name, results, train, train_part, dev, test, item_ids, item_index, student_id, cfg):
    out.mkdir(parents=True, exist_ok=True)
    for split, instances in (("train", train), ("test", test)):
        idx, val = results[split]
        np.savez_compressed(out / f"candidates_{split}.npz", query_ids=[x["query_id"] for x in instances],
                            cand_idx=idx.astype(np.int32), cand_score=val.astype(np.float32))
    pos = {x["query_id"]: i for i, x in enumerate(train)}
    report = {"config": cfg}
    for part_name, part in (("dev", dev), ("train16k", train_part)):
        rows = [pos[x["query_id"]] for x in part]
        report[part_name] = metrics(results["train"][0][rows], np.array([item_index[x["item_id"]] for x in part]))
        print(f"{name:8s} {part_name:9s}", format_metrics(report[part_name]), flush=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    write_submission(out / f"{student_id}_final.csv", [x["query_id"] for x in test],
                     item_ids[results["test"][0][:, :10]].tolist(), item_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split", default="splits/split_seed42.json")
    ap.add_argument("--config", default="configs/dense.json")
    ap.add_argument("--bm25_dir", default="outputs/bm25")
    ap.add_argument("--student_id", default="studentID")
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--model", help="hub name or fine-tuned checkpoint dir; overrides the config")
    ap.add_argument("--name", help="output name for --model (outputs/dense_<name>, outputs/hybrid_<name>)")
    ap.add_argument("--hybrid_weight", type=float, help="dense weight in the hybrid; overrides the config")
    args = ap.parse_args()
    set_seed()

    cfg = json.loads(Path(args.config).read_text())
    if args.model:
        assert args.name, "--model needs --name"
        cfg["model"] = args.model
    if args.hybrid_weight is not None:
        cfg["hybrid_weights"] = [1.0, args.hybrid_weight]
    catalog, train, test = load_all(args.data_dir)
    train_part, dev = load_split(train, args.split)
    item_ids = np.array([c["item_id"] for c in catalog])
    item_index = {iid: i for i, iid in enumerate(item_ids)}
    short = args.name or cfg["model"].split("/")[-1]
    cache = Path("outputs/dense") / short
    cache.mkdir(parents=True, exist_ok=True)
    stamp = cache / "model.txt"  # embeddings cached under a name must come from one model only
    if stamp.exists():
        assert stamp.read_text() == cfg["model"], f"{cache} holds embeddings of {stamp.read_text()}; use another --name"
    else:
        stamp.write_text(cfg["model"])
    print("config:", cfg, flush=True)

    enc = Encoder(cfg["model"], max_length=cfg["doc_max_length"])
    docs = cached(cache / f"catalog_{cfg['doc_name']}.npy",
                  lambda: enc.encode([doc_text(c, cfg["doc_fields"]) for c in catalog], "doc", batch_size=128))
    enc.max_length = cfg["query_max_length"]
    dense, hybrid = {}, {}
    for split, instances in (("train", train), ("test", test)):
        q = cached(cache / f"{split}_all_concat.npy",
                   lambda: enc.encode([" ".join(clean(r["text"]) for r in x["reviews"]) for x in instances],
                                      "query", batch_size=32))
        dense[split] = dense_rank(q, docs, k=args.k)
        bm = np.load(Path(args.bm25_dir) / f"candidates_{split}.npz")
        assert list(bm["query_ids"]) == [x["query_id"] for x in instances]
        hybrid[split] = fuse([(bm["cand_idx"], bm["cand_score"]), dense[split]],
                             weights=cfg["hybrid_weights"], mode=cfg["hybrid_mode"], k=args.k)
        print(f"{split}: dense and hybrid candidates ready", flush=True)

    common = (train, train_part, dev, test, item_ids, item_index, args.student_id, cfg)
    evaluate_and_save(Path(f"outputs/dense_{short}"), "dense", dense, *common)
    evaluate_and_save(Path(f"outputs/hybrid_{args.name}" if args.name else "outputs/hybrid"), "hybrid", hybrid, *common)


if __name__ == "__main__":
    main()
