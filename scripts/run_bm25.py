"""Run the tuned BM25 retriever: dev metrics, top-k candidates for all train/test instances, Kaggle CSV."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bm25 import BM25Retriever  # noqa: E402
from src.data import load_all, load_split  # noqa: E402
from src.evaluate import format_metrics, metrics  # noqa: E402
from src.submission import write_submission  # noqa: E402
from src.text import Tokenizer  # noqa: E402
from src.utils import set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split", default="splits/split_seed42.json")
    ap.add_argument("--config", default="configs/bm25.json")
    ap.add_argument("--out_dir", default="outputs/bm25")
    ap.add_argument("--student_id", default="studentID")
    ap.add_argument("--k", type=int, default=200)
    args = ap.parse_args()
    set_seed()

    cfg = json.loads(Path(args.config).read_text())
    catalog, train, test = load_all(args.data_dir)
    train_part, dev = load_split(train, args.split)
    item_ids = np.array([c["item_id"] for c in catalog])
    item_index = {iid: i for i, iid in enumerate(item_ids)}

    retriever = BM25Retriever(catalog, Tokenizer(stem=cfg["stem"]), cfg["k1"], cfg["b"],
                              cfg["field_weights"], cfg["tf_mode"], cfg["agg"])
    retriever.fit_review_idf(train + test, cfg.get("review_idf_alpha", 0))
    print("config:", cfg, flush=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, instances in (("train", train), ("test", test)):
        idx, val = retriever.search(instances, k=args.k)
        results[name] = idx
        np.savez_compressed(out / f"candidates_{name}.npz", query_ids=[x["query_id"] for x in instances],
                            cand_idx=idx, cand_score=val)
        print(f"{name}: saved top-{args.k} candidates for {len(instances)} instances", flush=True)

    # BM25 has no training, so the 16,000 non-dev train instances are a second, untuned evaluation set
    pos = {x["query_id"]: i for i, x in enumerate(train)}
    report = {"config": cfg}
    for name, part in (("dev", dev), ("train16k_untuned", train_part)):
        rows = [pos[x["query_id"]] for x in part]
        gold = np.array([item_index[x["item_id"]] for x in part])
        report[name] = metrics(results["train"][rows], gold)
        print(f"{name:17s}", format_metrics(report[name]))
    (out / "metrics.json").write_text(json.dumps(report, indent=2))

    path = write_submission(out / f"{args.student_id}_final.csv", [x["query_id"] for x in test],
                            item_ids[results["test"][:, :10]].tolist(), item_ids)
    print("submission:", path)


if __name__ == "__main__":
    main()
