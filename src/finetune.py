"""Contrastive bi-encoder fine-tuning: in-batch negatives plus hard negatives taken from retrieval candidates."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .dense import load_spec, pool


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
