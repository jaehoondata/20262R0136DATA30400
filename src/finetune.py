"""Fine-tuning helpers: contrastive bi-encoder training, hard negatives from retrieval candidates, and the
checkpoint/resume logic shared with the reranker."""
import contextlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .dense import load_spec, pool


def candidates_for(path, instances):
    """Rows of a candidates npz (cand_idx, cand_score) in the order of the given instances."""
    c = np.load(path)
    pos = {q: i for i, q in enumerate(c["query_ids"])}
    rows = [pos[x["query_id"]] for x in instances]
    return c["cand_idx"][rows], c["cand_score"][rows]


def autocast(device):
    """bf16 autocast on CUDA (the L4 supports it); full precision elsewhere."""
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else contextlib.nullcontext()


def save_state(model, opt, sched, path, epoch, step):
    """Write weights and optimizer state to a temp dir, then swap it in, so a crash never leaves a broken path."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save(tmp)
    torch.save({"epoch": epoch, "step": step, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
               tmp / "trainer_state.pt")
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)


def load_state(path, opt, sched):
    """Restore optimizer, scheduler and RNG state saved by save_state; returns (epoch, step) to continue from."""
    st = torch.load(Path(path) / "trainer_state.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(st["optimizer"])
    sched.load_state_dict(st["scheduler"])
    torch.set_rng_state(st["torch_rng"])
    if st["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda_rng"])
    return st["epoch"], st["step"]


def sample_negatives(cand_idx, gold, n, lo, hi, rng):
    """n distinct candidates ranked in [lo, hi) for each query, never its gold item."""
    out = np.empty((len(gold), n), np.int64)
    for i, (cands, g) in enumerate(zip(cand_idx, gold)):
        pool_ = cands[lo:hi]
        out[i] = rng.choice(pool_[pool_ != g], n, replace=False)
    return out


def contrastive_loss(q, d, doc_ids, temperature):
    """InfoNCE over every doc in the batch.

    q: (B, h) normalized queries. d: (D, h) normalized docs whose first B rows are the positives in query order.
    doc_ids: (D,) catalog indices; another copy of query i's gold item is masked out of its negatives.
    """
    b = len(q)
    logits = q @ d.T / temperature
    same = doc_ids[None, :] == doc_ids[:b, None]
    same[torch.arange(b), torch.arange(b)] = False
    logits = logits.masked_fill(same, float("-inf"))
    return F.cross_entropy(logits, torch.arange(b, device=q.device))


class BiEncoder(torch.nn.Module):
    """Shared query/doc encoder with the pooling and prefixes of its base model."""

    def __init__(self, name, grad_checkpointing=False):
        super().__init__()
        self.spec = load_spec(name)
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name)
        if grad_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(self, texts, kind, max_length):
        prefix = self.spec["query_prefix" if kind == "query" else "doc_prefix"]
        batch = self.tok([prefix + t for t in texts], padding=True, truncation=True, pad_to_multiple_of=64,
                         max_length=max_length, return_tensors="pt").to(self.model.device)
        hidden = self.model(**batch).last_hidden_state
        return F.normalize(pool(hidden, batch["attention_mask"], self.spec["pooling"]).float(), dim=-1)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        (path / "encoder_spec.json").write_text(json.dumps(self.spec))
