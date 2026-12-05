"""Rerank first-stage candidates with a trained cross-encoder.

--split test: rerank the test candidates and write the Kaggle CSV (best item first) to <out_dir>/.
--split dev: rerank the dev candidates and print metrics for a grid of fusion weights; only meaningful for a
checkpoint trained with --train_on train16k, since dev is part of the "all" training data.
The final order of the top rerank_k is z(reranker) + weight * z(first stage); scores are cached in
<out_dir>/scores_<split>.npz, so trying another weight needs no GPU.
--chunk_size N scores the queries in blocks of N saved under <out_dir>/parts/, so a stopped run resumes from the last
finished block; --num_shards S --shard i scores only every S-th block (i, i+S, ...), so several GPUs can share one
split. The scores are assembled once all blocks exist in <out_dir>/parts/ (copy the other machines' blocks there).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_all, load_split  # noqa: E402
from src.dense import clean, doc_text, get_device  # noqa: E402
from src.evaluate import format_metrics, metrics  # noqa: E402
from src.finetune import autocast, candidates_for  # noqa: E402
from src.rerank import CrossEncoder, PairBuilder, rerank, score_candidates  # noqa: E402
from src.submission import write_submission  # noqa: E402
from src.utils import set_seed  # noqa: E402

DEV_WEIGHTS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split_file", default="splits/split_seed42.json")
    ap.add_argument("--config", default="configs/rerank.json")
    ap.add_argument("--ckpt", required=True, help="reranker checkpoint directory (e.g. outputs/rerank/.../epoch2)")
    ap.add_argument("--candidates", required=True, help="first-stage candidates npz covering the chosen split")
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--weight", type=float, default=0.0, help="first-stage weight in the final fusion")
    ap.add_argument("--rerank_k", type=int)
    ap.add_argument("--out_dir", default="outputs/rerank_final")
    ap.add_argument("--student_id", default="studentID")
    ap.add_argument("--chunk_size", type=int, default=0, help="score queries in resumable blocks of this size")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    args = ap.parse_args()
    set_seed()

    cfg = json.loads(Path(args.config).read_text())
    k = args.rerank_k or cfg["rerank_k"]
    catalog, train, test = load_all(args.data_dir)
    instances = load_split(train, args.split_file)[1] if args.split == "dev" else test
    item_ids = np.array([c["item_id"] for c in catalog])
    cand_idx, first = candidates_for(args.candidates, instances)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cache = out / f"scores_{args.split}.npz"
    meta = {"ckpt": args.ckpt, "candidates": args.candidates, "rerank_k": k}
    if cache.exists() and json.loads(str(np.load(cache)["meta"])) == meta:
        rr = np.load(cache)["rerank_score"]
        print(f"loaded cached scores from {cache}", flush=True)
    else:
        n = len(instances)
        size = args.chunk_size or n
        blocks = list(range(0, n, size))
        parts = out / "parts"
        part = lambda b: parts / f"scores_{args.split}_{b:06d}.npz"  # noqa: E731
        mine = [b for i, b in enumerate(blocks) if i % args.num_shards == args.shard]
        todo = [b for b in mine if not (args.chunk_size and part(b).exists()
                                        and json.loads(str(np.load(part(b))["meta"])) == meta)]
        if todo:
            device = get_device()
            model = CrossEncoder(args.ckpt).to(device)
            builder = PairBuilder(model.tok, cfg["max_length"], cfg["doc_max_length"])
            doc_tokens = builder.tokenize_docs([doc_text(c, cfg["doc_fields"]) for c in catalog])
            print(f"scoring {sum(min(size, n - b) for b in todo)} of {n} {args.split} queries x top {k} candidates "
                  f"on {device}", flush=True)
            if args.chunk_size:
                parts.mkdir(exist_ok=True)
        rr_blocks = {}
        for b in todo:
            sub = instances[b:b + size]
            q_tokens = builder.tokenize_queries([[clean(r["text"]) for r in x["reviews"]] for x in sub])
            rr_blocks[b] = score_candidates(model, builder, q_tokens, doc_tokens, cand_idx[b:b + size, :k],
                                            cfg["eval_batch_size"], lambda: autocast(device))
            if args.chunk_size:
                np.savez_compressed(part(b), rerank_score=rr_blocks[b], meta=json.dumps(meta))
                print(f"block {b}-{b + len(sub)} done", flush=True)
        if args.chunk_size:
            missing = [b for b in blocks if not part(b).exists()]
            if missing:
                print(f"{len(missing)} of {len(blocks)} blocks still missing in {parts}; run the other shards and "
                      f"copy their blocks here, then run this command again", flush=True)
                return
            loaded = [np.load(part(b)) for b in blocks]
            assert all(json.loads(str(z["meta"])) == meta for z in loaded), "blocks come from a different setting"
            rr = np.concatenate([z["rerank_score"] for z in loaded])
        else:
            rr = rr_blocks[0]
        np.savez_compressed(cache, query_ids=[x["query_id"] for x in instances], cand_idx=cand_idx[:, :k],
                            first_score=first[:, :k], rerank_score=rr, meta=json.dumps(meta))

    if args.split == "dev":
        gold = np.array([{iid: i for i, iid in enumerate(item_ids)}[x["item_id"]] for x in instances])
        report = {"first_stage": metrics(cand_idx, gold)}
        for w in DEV_WEIGHTS:
            report[f"rerank_w{w}"] = metrics(rerank(cand_idx, first, rr, w), gold)
        for name, m in report.items():
            print(f"dev {name:14s} {format_metrics(m)}", flush=True)
        (out / "metrics_dev.json").write_text(json.dumps({**meta, **report}, indent=2))
    else:
        ranked = rerank(cand_idx, first, rr, args.weight)
        np.savez_compressed(out / "candidates_test.npz", query_ids=[x["query_id"] for x in instances],
                            cand_idx=ranked.astype(np.int32))
        path = write_submission(out / f"{args.student_id}_final.csv", [x["query_id"] for x in instances],
                                item_ids[ranked[:, :10]].tolist(), item_ids)
        (out / "run_config.json").write_text(json.dumps({**meta, "weight": args.weight}, indent=2))
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
