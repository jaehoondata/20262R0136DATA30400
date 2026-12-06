"""Combine the cached scores of several rerankers (scripts/rerank.py outputs) into one ranking.

Each reranker's scores are z-normalized per query and summed with equal weights; the final order of the top K is
z(sum) + weight * z(first stage), as in scripts/rerank.py. All score files must cover the same queries and the same
candidates.

  python scripts/ensemble.py --scores A/scores_test.npz B/scores_test.npz --weight 0.25 --out_dir outputs/ensemble_final
  python scripts/ensemble.py --scores A/scores_dev.npz B/scores_dev.npz --split dev     (prints the dev weight grid)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_all, load_split  # noqa: E402
from src.evaluate import format_metrics, metrics  # noqa: E402
from src.rerank import rerank, zscore  # noqa: E402
from src.submission import write_submission  # noqa: E402
from src.utils import set_seed  # noqa: E402

DEV_WEIGHTS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split_file", default="splits/split_seed42.json")
    ap.add_argument("--scores", nargs="+", required=True, help="scores_<split>.npz files written by scripts/rerank.py")
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--weight", type=float, default=0.25, help="first-stage weight in the final fusion")
    ap.add_argument("--out_dir", default="outputs/ensemble_final")
    ap.add_argument("--student_id", default="studentID")
    args = ap.parse_args()
    set_seed()

    files = [np.load(p) for p in args.scores]
    ref = files[0]
    for p, f in zip(args.scores[1:], files[1:]):
        assert list(f["query_ids"]) == list(ref["query_ids"]), f"{p}: query order differs from {args.scores[0]}"
        assert (f["cand_idx"] == ref["cand_idx"]).all(), f"{p}: candidates differ from {args.scores[0]}"
    cand_idx, first = ref["cand_idx"], ref["first_score"]
    summed = sum(zscore(f["rerank_score"]) for f in files)

    catalog, train, test = load_all(args.data_dir)
    instances = load_split(train, args.split_file)[1] if args.split == "dev" else test
    assert [x["query_id"] for x in instances] == list(ref["query_ids"]), "score files do not match the split"
    item_ids = np.array([c["item_id"] for c in catalog])

    if args.split == "dev":
        item_index = {iid: i for i, iid in enumerate(item_ids)}
        gold = np.array([item_index[x["item_id"]] for x in instances])
        for name, rr in [(f"model{i + 1}", f["rerank_score"]) for i, f in enumerate(files)] + [("ensemble", summed)]:
            for w in DEV_WEIGHTS:
                print(f"dev {name:9s} w{w:<5} {format_metrics(metrics(rerank(cand_idx, first, rr, w), gold))}")
        return

    ranked = rerank(cand_idx, first, summed, args.weight)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = write_submission(out / f"{args.student_id}_final.csv", [x["query_id"] for x in instances],
                            item_ids[ranked[:, :10]].tolist(), item_ids)
    (out / "run_config.json").write_text(json.dumps({"scores": args.scores, "weight": args.weight}, indent=2))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
