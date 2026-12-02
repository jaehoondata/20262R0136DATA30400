"""Cross-encoder reranking: each (reviews, product) pair is read jointly by one transformer and given a score."""
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def fair_lengths(lengths, budget):
    """Shrink lengths to sum to at most budget, cutting the longest first; items under the common cap stay whole."""
    if sum(lengths) <= budget:
        return list(lengths)
    out, left = [0] * len(lengths), budget
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    for k, i in enumerate(order):
        out[i] = min(lengths[i], left // (len(order) - k))
        left -= out[i]
    return out


class PairBuilder:
    """Model inputs for (query, doc) pairs, built from pre-tokenized reviews and docs.

    The doc keeps at most doc_max_length tokens and the query gets the rest of max_length. That query budget is
    shared fairly among the five reviews: plain end-truncation of the joined reviews would drop the last reviews
    whole whenever the first ones are long.
    """

    def __init__(self, tok, max_length, doc_max_length, review_sep="|"):
        self.tok = tok
        self.max_length = max_length
        self.doc_max_length = doc_max_length
        self.sep = tok(review_sep, add_special_tokens=False)["input_ids"]
        self.n_special = tok.num_special_tokens_to_add(pair=True)
        self.with_types = "token_type_ids" in tok.model_input_names

    def tokenize_docs(self, texts):
        return self.tok(texts, add_special_tokens=False, truncation=True, max_length=self.doc_max_length)["input_ids"]

    def tokenize_queries(self, review_lists):
        """Per query, a list of review strings -> per query, a list of token-id lists (one per review)."""
        flat = [r for reviews in review_lists for r in reviews]
        ids = self.tok(flat, add_special_tokens=False, truncation=True, max_length=self.max_length)["input_ids"]
        out, i = [], 0
        for reviews in review_lists:
            out.append(ids[i:i + len(reviews)])
            i += len(reviews)
        return out

    def pair(self, reviews, doc):
        budget = self.max_length - self.n_special - len(doc) - len(self.sep) * (len(reviews) - 1)
        q = []
        for k, (r, n) in enumerate(zip(reviews, fair_lengths([len(r) for r in reviews], budget))):
            q += (self.sep if k else []) + r[:n]
        feat = {"input_ids": self.tok.build_inputs_with_special_tokens(q, doc)}
        if self.with_types:
            feat["token_type_ids"] = self.tok.create_token_type_ids_from_sequences(q, doc)
            assert len(feat["token_type_ids"]) == len(feat["input_ids"])
        return feat

    def batch(self, pairs, device):
        """Right-padded tensors for [(review token lists, doc tokens), ...]; length rounded up to a multiple of 64."""
        feats = [self.pair(r, d) for r, d in pairs]
        n = min(-(-max(len(f["input_ids"]) for f in feats) // 64) * 64, self.max_length)
        out = {"input_ids": torch.full((len(feats), n), self.tok.pad_token_id, dtype=torch.long),
               "attention_mask": torch.zeros((len(feats), n), dtype=torch.long)}
        if self.with_types:
            out["token_type_ids"] = torch.zeros((len(feats), n), dtype=torch.long)
        for i, f in enumerate(feats):
            m = len(f["input_ids"])
            out["input_ids"][i, :m] = torch.tensor(f["input_ids"])
            out["attention_mask"][i, :m] = 1
            if self.with_types:
                out["token_type_ids"][i, :m] = torch.tensor(f["token_type_ids"])
        return {k: v.to(device) for k, v in out.items()}


class CrossEncoder(torch.nn.Module):
    """A pretrained encoder with a one-logit head on top of its [CLS] state."""

    def __init__(self, name, grad_checkpointing=False):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1)
        if grad_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(self, batch):
        return self.model(**batch).logits.squeeze(-1).float()

    def save(self, path):
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)


def listwise_loss(scores):
    """Softmax cross-entropy over each query's group (B, G) whose column 0 is the gold item."""
    return F.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long, device=scores.device))


@torch.no_grad()
def score_candidates(model, builder, q_tokens, doc_tokens, cand_idx, batch_size, amp, log_every=200):
    """(n, K) scores of query i against each of its K candidates cand_idx[i]."""
    model.eval()
    device = next(model.parameters()).device
    n, k = cand_idx.shape
    out = np.zeros(n * k, np.float32)
    t0, n_batches = time.time(), -(-n * k // batch_size)
    for b, s in enumerate(range(0, n * k, batch_size)):
        flat = np.arange(s, min(s + batch_size, n * k))
        batch = builder.batch([(q_tokens[f // k], doc_tokens[cand_idx[f // k, f % k]]) for f in flat], device)
        with amp():
            out[flat] = model(batch).cpu().numpy()
        if (b + 1) % log_every == 0:
            rate = (time.time() - t0) / (b + 1)
            print(f"  scored {b + 1}/{n_batches} batches, eta {rate * (n_batches - b - 1) / 60:.0f}min", flush=True)
    return out.reshape(n, k)


def zscore(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def rerank(cand_idx, first_score, rr_score, weight=0.0):
    """Reorder each query's top K = rr_score.shape[1] candidates by z(reranker) + weight * z(first stage).

    Candidates below rank K keep their first-stage order after the reranked block.
    """
    k = rr_score.shape[1]
    s = zscore(rr_score) + weight * zscore(first_score[:, :k])
    order = np.argsort(-s, axis=1, kind="stable")
    return np.concatenate([np.take_along_axis(cand_idx[:, :k], order, 1), cand_idx[:, k:]], 1)
