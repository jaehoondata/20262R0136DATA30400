"""Apply the train-gold penalty (src/postprocess.py) to a candidates npz and evaluate it or write the Kaggle CSV.

--split test: the penalized items are the gold items of all 20,000 training instances; writes <out_dir>/<id>_final.csv.
--split dev: simulation on the dev split; the penalized items are the train16k gold items (the dev golds are not
among them, as at test time the test golds are assumed not to be train golds). Prints R@10 for a grid of penalties.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_all, load_split  # noqa: E402
from src.evaluate import format_metrics, metrics  # noqa: E402
from src.finetune import candidates_for  # noqa: E402
from src.postprocess import rescore  # noqa: E402
from src.submission import write_submission  # noqa: E402
from src.utils import set_seed  # noqa: E402

DEV_PENALTIES = (0.0, 1.0, 2.0, 3.0, 4.0, float("inf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split_file", default="splits/split_seed42.json")
    ap.add_argument("--candidates", required=True, help="npz with cand_idx/cand_score covering the chosen split")
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--penalty", type=float, default=3.0, help="z-score units subtracted from train gold items")
    ap.add_argument("--out_dir", default="outputs/postprocess")
    ap.add_argument("--student_id", default="studentID")
    args = ap.parse_args()
    set_seed()

    catalog, train, test = load_all(args.data_dir)
    train_part, dev = load_split(train, args.split_file)
    item_ids = np.array([c["item_id"] for c in catalog])
    index = {iid: i for i, iid in enumerate(item_ids)}
    mask = np.zeros(len(catalog), bool)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.split == "dev":
        mask[[index[x["item_id"]] for x in train_part]] = True
        cand_idx, score = candidates_for(args.candidates, dev)
        gold = np.array([index[x["item_id"]] for x in dev])
        report = {}
        for p in DEV_PENALTIES:
            report[f"penalty_{p}"] = metrics(rescore(cand_idx, score, mask, p)[0], gold)
            print(f"dev penalty {p:<4} {format_metrics(report[f'penalty_{p}'])}", flush=True)
        (out / "metrics_dev.json").write_text(json.dumps({"candidates": args.candidates, **report}, indent=2))
    else:
        mask[[index[x["item_id"]] for x in train]] = True
        cand_idx, score = candidates_for(args.candidates, test)
        ranked, z = rescore(cand_idx, score, mask, args.penalty)
        np.savez_compressed(out / "candidates_test.npz", query_ids=[x["query_id"] for x in test],
                            cand_idx=ranked.astype(np.int32), cand_score=z.astype(np.float32))
        path = write_submission(out / f"{args.student_id}_final.csv", [x["query_id"] for x in test],
                                item_ids[ranked[:, :10]].tolist(), item_ids)
        (out / "run_config.json").write_text(json.dumps({"candidates": args.candidates, "penalty": args.penalty}))
        share = mask[ranked[:, :10]].mean()
        print(f"wrote {path} | share of train gold items in the top 10: {share:.3f}", flush=True)


if __name__ == "__main__":
    main()
