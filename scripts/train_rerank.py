"""Train a cross-encoder reranker listwise: each query's gold item against negatives from retrieval candidates.

Config: configs/rerank.json. Negatives come from train_candidates (zero-shot BM25+Contriever hybrid by default), not
from a bi-encoder fine-tuned on the same queries, whose candidates for its own training queries would be too easy.
configs/rerank_deberta_cf.json instead takes cross-fitted fine-tuned candidates (scripts/crossfit.py), where each
query's candidates come from a bi-encoder that did not see it.
--train_on train16k: after every epoch, rerank the top rerank_k of eval_candidates for the dev queries, print
metrics and save the scores (dev_scores_epoch<N>.npz) for tuning the fusion weight.
--train_on all: train on all 20k train instances for the Kaggle submission (scripts/rerank.py applies it).
Checkpoints: <out_dir>/epoch<N>/ and <out_dir>/last/ (every save_every_steps); --resume continues from last/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_all, load_split  # noqa: E402
from src.dense import clean, doc_text, get_device  # noqa: E402
from src.evaluate import format_metrics, metrics  # noqa: E402
from src.finetune import autocast, candidates_for, load_state, sample_negatives, save_state  # noqa: E402
from src.rerank import CrossEncoder, PairBuilder, listwise_loss, rerank, score_candidates  # noqa: E402
from src.utils import set_seed  # noqa: E402

FUSION_WEIGHTS = (0.0, 0.25, 0.5, 1.0)


def reviews_of(instances):
    return [[clean(r["text"]) for r in x["reviews"]] for x in instances]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split", default="splits/split_seed42.json")
    ap.add_argument("--config", default="configs/rerank.json")
    ap.add_argument("--train_on", choices=("train16k", "all"), default="train16k")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training instances (smoke test)")
    ap.add_argument("--eval_limit", type=int, default=0, help="evaluate on the first N dev instances only")
    ap.add_argument("--base_model")
    ap.add_argument("--eval_candidates", help="override the config's eval_candidates npz")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--negatives", type=int)
    ap.add_argument("--rerank_k", type=int)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    for k in ("base_model", "eval_candidates", "epochs", "batch_size", "negatives", "rerank_k"):
        if getattr(args, k):
            cfg[k] = getattr(args, k)
    seed = cfg.get("seed", 42)
    set_seed(seed)
    out = Path(args.out_dir or f"outputs/rerank/{Path(args.config).stem}_{args.train_on}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps({"config": cfg, "args": vars(args)}, indent=2))

    catalog, train, _ = load_all(args.data_dir)
    train_part, dev = load_split(train, args.split)
    instances = train_part if args.train_on == "train16k" else train
    if args.limit:
        instances = instances[:args.limit]
    item_index = {c["item_id"]: i for i, c in enumerate(catalog)}
    gold = np.array([item_index[x["item_id"]] for x in instances])
    # "{train_on}" in the path picks the cross-fitted candidates that match --train_on (scripts/crossfit.py)
    cand_idx, _ = candidates_for(cfg["train_candidates"].format(train_on=args.train_on), instances)

    device = get_device()
    last = out / "last"
    resuming = args.resume and (last / "trainer_state.pt").exists()
    model = CrossEncoder(str(last) if resuming else cfg["base_model"], cfg["grad_checkpointing"]).to(device)
    builder = PairBuilder(model.tok, cfg["max_length"], cfg["doc_max_length"])
    t = time.time()
    doc_tokens = builder.tokenize_docs([doc_text(c, cfg["doc_fields"]) for c in catalog])
    q_tokens = builder.tokenize_queries(reviews_of(instances))
    if args.train_on == "train16k":
        dev_eval = dev[:args.eval_limit] if args.eval_limit else dev
        dev_tokens = builder.tokenize_queries(reviews_of(dev_eval))
        dev_gold = np.array([item_index[x["item_id"]] for x in dev_eval])
        dev_idx, dev_score = candidates_for(cfg["eval_candidates"], dev_eval)
    print(f"tokenized in {time.time() - t:.0f}s", flush=True)

    bs, group = cfg["batch_size"], 1 + cfg["negatives"]
    steps = len(instances) // bs
    total = steps * cfg["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total), total)
    start_epoch = start_step = 0
    if resuming:
        start_epoch, start_step = load_state(last, opt, sched)
        print(f"resumed from {last}: epoch {start_epoch + 1}, step {start_step}", flush=True)

    print(f"device {device} | {cfg['base_model']} | {len(instances)} instances | batch {bs} queries x {group} "
          f"docs (gold + {cfg['negatives']} negatives from ranks {cfg['negative_ranks']}) "
          f"| {steps} steps/epoch x {cfg['epochs']} epochs", flush=True)
    log = (out / "train_log.tsv").open("a")
    t0, done = time.time(), 0
    model.train()
    for epoch in range(start_epoch, cfg["epochs"]):
        # order and negatives depend only on (seed, epoch), so a resumed run sees the same batches
        rng = np.random.default_rng(seed + epoch)
        order = rng.permutation(len(instances))
        negs = sample_negatives(cand_idx, gold, cfg["negatives"], *cfg["negative_ranks"], rng)
        for step in range(start_step if epoch == start_epoch else 0, steps):
            b = order[step * bs:(step + 1) * bs]
            groups = np.concatenate([gold[b, None], negs[b]], 1)
            batch = builder.batch([(q_tokens[i], doc_tokens[j]) for i, row in zip(b, groups) for j in row], device)
            with autocast(device):
                scores = model(batch)
            loss = listwise_loss(scores.view(len(b), group))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            done += 1
            g = epoch * steps + step + 1
            if g % cfg["log_every"] == 0 or step == steps - 1:
                per_step = (time.time() - t0) / done
                print(f"epoch {epoch + 1} step {step + 1}/{steps} loss {loss.item():.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {per_step:.2f}s/step "
                      f"eta {per_step * (total - g) / 60:.0f}min", flush=True)
                log.write(f"{epoch + 1}\t{step + 1}\t{loss.item():.5f}\t{sched.get_last_lr()[0]:.3e}\t{per_step:.3f}\n")
                log.flush()
            if cfg["save_every_steps"] and g % cfg["save_every_steps"] == 0:
                save_state(model, opt, sched, last, epoch, step + 1)
        save_state(model, opt, sched, last, epoch + 1, 0)
        model.save(out / f"epoch{epoch + 1}")
        if device == "cuda":
            print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        if args.train_on == "train16k":
            t = time.time()
            k = cfg["rerank_k"]
            rr = score_candidates(model, builder, dev_tokens, doc_tokens, dev_idx[:, :k], cfg["eval_batch_size"],
                                  lambda: autocast(device))
            np.savez_compressed(out / f"dev_scores_epoch{epoch + 1}.npz", query_ids=[x["query_id"] for x in dev_eval],
                                cand_idx=dev_idx[:, :k], first_score=dev_score[:, :k], rerank_score=rr)
            res = {"first_stage": metrics(dev_idx, dev_gold)}
            for w in FUSION_WEIGHTS:
                res[f"rerank_w{w}"] = metrics(rerank(dev_idx, dev_score, rr, w), dev_gold)
            for name, m in res.items():
                print(f"  dev epoch {epoch + 1} {name:14s} {format_metrics(m)}", flush=True)
            print(f"  eval took {(time.time() - t) / 60:.1f} min", flush=True)
            with (out / "eval.jsonl").open("a") as f:
                f.write(json.dumps({"epoch": epoch + 1, "n_dev": len(dev_gold), "rerank_k": k,
                                    "eval_candidates": cfg["eval_candidates"], **res}) + "\n")
            model.train()


if __name__ == "__main__":
    main()
