"""Fine-tune a bi-encoder with in-batch and hard negatives (config: configs/ft_dense.json).

--train_on train16k: train on the 16k split and evaluate on dev after every epoch (for choosing settings).
--train_on all: train on all 20k train instances with the chosen settings (for the Kaggle submission).
--pseudo_labels: extra training pairs for unlabeled queries, a JSON {query_id: item_id} (self-training); their hard
negatives come from --pseudo_candidates, candidate npz files that cover those queries.
--synthetic: extra pairs from GPT-written reviews of catalog items (gpt/synth_reviews.jsonl, one query of all the
item's synthetic reviews per item; items that are gold in the training queries are skipped). Their hard negatives come
from --synthetic_candidates (query ids "syn_<item_id>", e.g. the item's nearest catalog neighbours).
Checkpoints go to <out_dir>/epoch<N>/ and <out_dir>/last/; --resume continues from last/ (saved every
save_every_steps), so a stopped notebook can pick up where it left off.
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
from src.dense import Encoder, doc_text, get_device, query_text  # noqa: E402
from src.evaluate import format_metrics, metrics  # noqa: E402
from src.finetune import (BiEncoder, autocast, candidates_for, contrastive_loss, load_state,  # noqa: E402
                          sample_negatives, save_state)
from src.fusion import dense_rank, fuse  # noqa: E402
from src.utils import set_seed  # noqa: E402


def evaluate(ckpt, cfg, docs, queries, gold, bm25):
    """Dense and BM25-hybrid metrics of a saved checkpoint over the full catalog."""
    enc = Encoder(str(ckpt), max_length=cfg["doc_max_length"])
    d = enc.encode(docs, "doc", batch_size=128)
    enc.max_length = cfg["query_max_length"]
    q = enc.encode(queries, "query", batch_size=32)
    del enc
    dense = dense_rank(q, d)
    out = {"dense": metrics(dense[0], gold)}
    for w in (0.5, 1.0, 2.0):
        out[f"hybrid_w{w}"] = metrics(fuse([bm25, dense], weights=[1.0, w], mode="z")[0], gold)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split", default="splits/split_seed42.json")
    ap.add_argument("--config", default="configs/ft_dense.json")
    ap.add_argument("--bm25", default="outputs/bm25/candidates_train.npz")
    ap.add_argument("--train_on", choices=("train16k", "all"), default="train16k")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training instances (smoke test)")
    ap.add_argument("--eval_limit", type=int, default=0, help="evaluate on the first N dev instances only")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--pseudo_labels", help="JSON {query_id: item_id} of pseudo-labeled queries (train or test)")
    ap.add_argument("--pseudo_candidates", nargs="*", default=[], help="candidate npz files covering those queries")
    ap.add_argument("--synthetic", help="JSONL of {item_id, reviews: [...]} written by scripts/gpt_expand.py")
    ap.add_argument("--synthetic_candidates", help="candidate npz for the synthetic queries (query ids syn_<item_id>)")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    for k in ("epochs", "batch_size"):
        if getattr(args, k):
            cfg[k] = getattr(args, k)
    seed = cfg.get("seed", 42)
    set_seed(seed)
    out = Path(args.out_dir or f"outputs/ft_dense/{Path(args.config).stem}_{args.train_on}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps({"config": cfg, "args": vars(args)}, indent=2))

    catalog, train, _ = load_all(args.data_dir)
    train_part, dev = load_split(train, args.split)
    instances = train_part if args.train_on == "train16k" else train
    if args.limit:
        instances = instances[:args.limit]
    item_index = {c["item_id"]: i for i, c in enumerate(catalog)}
    docs = [doc_text(c, cfg["doc_fields"]) for c in catalog]
    cand_idx, _ = candidates_for(cfg["candidates"], instances)
    if args.pseudo_labels:
        labels = json.loads(Path(args.pseudo_labels).read_text())
        by_id = {x["query_id"]: x for x in train + load_all(args.data_dir)[2]}
        pseudo = [{**by_id[q], "item_id": item} for q, item in labels.items()]
        cands = {}
        for path in args.pseudo_candidates:
            c = np.load(path)
            cands.update(zip(c["query_ids"], c["cand_idx"]))
        cand_idx = np.concatenate([cand_idx, np.stack([cands[x["query_id"]] for x in pseudo])])
        instances = instances + pseudo
        print(f"added {len(pseudo)} pseudo-labeled pairs", flush=True)
    if args.synthetic:
        seen = {x["item_id"] for x in instances}
        rows = [json.loads(line) for line in Path(args.synthetic).open()]
        synth = [{"query_id": f"syn_{r['item_id']}", "item_id": r["item_id"], "reviews": [{"text": t} for t in r["reviews"]]}
                 for r in rows if r["item_id"] not in seen]
        c = np.load(args.synthetic_candidates)
        cands = dict(zip(c["query_ids"], c["cand_idx"]))
        cand_idx = np.concatenate([cand_idx, np.stack([cands[x["query_id"]][:cand_idx.shape[1]] for x in synth])])
        instances = instances + synth
        print(f"added {len(synth)} synthetic-review pairs", flush=True)
    queries = [query_text(x) for x in instances]
    gold = np.array([item_index[x["item_id"]] for x in instances])
    if args.train_on == "train16k":
        dev_eval = dev[:args.eval_limit] if args.eval_limit else dev
        dev_queries = [query_text(x) for x in dev_eval]
        dev_gold = np.array([item_index[x["item_id"]] for x in dev_eval])
        bm25 = candidates_for(args.bm25, dev_eval)

    device = get_device()
    last = out / "last"
    resuming = args.resume and (last / "trainer_state.pt").exists()
    model = BiEncoder(str(last) if resuming else cfg["base_model"], cfg["grad_checkpointing"]).to(device)
    bs = cfg["batch_size"]
    steps = len(instances) // bs
    total = steps * cfg["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total), total)
    start_epoch = start_step = 0
    if resuming:
        start_epoch, start_step = load_state(last, opt, sched)
        print(f"resumed from {last}: epoch {start_epoch + 1}, step {start_step}", flush=True)

    print(f"device {device} | {len(instances)} instances | batch {bs} + {cfg['hard_negatives']} hard negatives each "
          f"| {steps} steps/epoch x {cfg['epochs']} epochs", flush=True)
    log = (out / "train_log.tsv").open("a")
    t0, done = time.time(), 0
    model.train()
    for epoch in range(start_epoch, cfg["epochs"]):
        # order and negatives depend only on (seed, epoch), so a resumed run sees the same batches
        rng = np.random.default_rng(seed + epoch)
        order = rng.permutation(len(instances))
        negs = sample_negatives(cand_idx, gold, cfg["hard_negatives"], *cfg["hard_negative_ranks"], rng)
        for step in range(start_step if epoch == start_epoch else 0, steps):
            b = order[step * bs:(step + 1) * bs]
            doc_rows = np.concatenate([gold[b], negs[b].ravel()])
            with autocast(device):
                q = model([queries[i] for i in b], "query", cfg["query_max_length"])
                d = model([docs[j] for j in doc_rows], "doc", cfg["doc_max_length"])
            loss = contrastive_loss(q, d, torch.as_tensor(doc_rows, device=device), cfg["temperature"])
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
        ckpt = out / f"epoch{epoch + 1}"
        model.save(ckpt)
        if device == "cuda":
            print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        if args.train_on == "train16k":
            t = time.time()
            res = evaluate(ckpt, cfg, docs, dev_queries, dev_gold, bm25)
            for name, m in res.items():
                print(f"  dev epoch {epoch + 1} {name:12s} {format_metrics(m)}", flush=True)
            print(f"  eval took {(time.time() - t) / 60:.1f} min", flush=True)
            with (out / "eval.jsonl").open("a") as f:
                f.write(json.dumps({"epoch": epoch + 1, "n_dev": len(dev_gold), **res}) + "\n")


if __name__ == "__main__":
    main()
