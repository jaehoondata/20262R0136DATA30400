"""Cross-fitted first-stage candidates for reranker training negatives.

A bi-encoder fine-tuned on a query ranks that query's gold item unrealistically high, so its candidates for its own
training queries are easier than the candidates a test query gets. Cross-fitting avoids this: the training queries
are split into two folds, a bi-encoder is trained on each fold, and every query gets its candidates from the
bi-encoder that did not see it.

  python scripts/crossfit.py split --base train16k     -> splits/cf_train16k_f{0,1}.json
  (train scripts/train_dense.py and run scripts/run_dense.py once per fold with --split <fold file>)
  python scripts/crossfit.py merge --base train16k     -> outputs/hybrid_cf_train16k/candidates_train.npz

In a fold file, "train" holds the fold's training queries and "dev" the held-out other fold.
--base all splits all 20k train instances (for the final model); --base train16k splits only the 16k part, so the
dev queries stay unseen for the dev evaluation.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_all, load_split  # noqa: E402
from src.evaluate import metrics  # noqa: E402
from src.utils import set_seed  # noqa: E402


def fold_path(base, f):
    return Path(f"splits/cf_{base}_f{f}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("split", "merge"))
    ap.add_argument("--base", choices=("train16k", "all"), default="train16k")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split", default="splits/split_seed42.json")
    args = ap.parse_args()
    set_seed()
    catalog, train, _ = load_all(args.data_dir)
    queries = load_split(train, args.split)[0] if args.base == "train16k" else train
    ids = [x["query_id"] for x in queries]

    if args.action == "split":
        order = np.random.default_rng(42).permutation(len(ids))
        halves = [sorted(ids[i] for i in order[: len(ids) // 2]), sorted(ids[i] for i in order[len(ids) // 2:])]
        for f in (0, 1):
            fold_path(args.base, f).write_text(json.dumps({"train": halves[f], "dev": halves[1 - f]}))
            print(f"wrote {fold_path(args.base, f)}: {len(halves[f])} train / {len(halves[1 - f])} held out")
        return

    # merge: each query takes its row from the bi-encoder of the fold that held it out
    item_index = {c["item_id"]: i for i, c in enumerate(catalog)}
    rows = {}
    for f in (0, 1):
        held_out = set(json.loads(fold_path(args.base, f).read_text())["dev"])
        c = np.load(f"outputs/hybrid_cf_{args.base}_f{f}/candidates_train.npz")
        qids, cand_idx, cand_score = c["query_ids"], c["cand_idx"], c["cand_score"]  # npz members load on each access
        for i, q in enumerate(qids):
            if q in held_out:
                rows[q] = (cand_idx[i], cand_score[i])
    assert set(rows) == set(ids), "every query must be held out by exactly one fold"
    out = Path(f"outputs/hybrid_cf_{args.base}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "candidates_train.npz", query_ids=np.array(ids),
                        cand_idx=np.stack([rows[q][0] for q in ids]), cand_score=np.stack([rows[q][1] for q in ids]))
    gold = np.array([item_index[x["item_id"]] for x in queries])
    report = metrics(np.stack([rows[q][0] for q in ids]), gold)
    (out / "metrics.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out}/candidates_train.npz ({len(ids)} queries); cross-fitted candidates on them: {report}")


if __name__ == "__main__":
    main()
