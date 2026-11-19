import json
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

_TAG = re.compile(r"<[^>]+>")

# Pooling and input prefixes each model was trained with. Only checkpoints whose training data is documented and
# free of Amazon QA/retrieval data are listed (see README).
MODEL_SPECS = {
    "facebook/contriever-msmarco": {"pooling": "mean", "query_prefix": "", "doc_prefix": ""},
    "sentence-transformers/msmarco-distilbert-base-tas-b": {"pooling": "cls", "query_prefix": "", "doc_prefix": ""},
}


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def clean(text):
    return " ".join(_TAG.sub(" ", text or "").split())


def doc_text(item, fields):
    """Catalog item as one passage, e.g. 'title | store | features'."""
    return " | ".join(clean(item[f]) for f in fields if item.get(f))


def query_text(instance):
    """The five reviews of an instance joined into one query."""
    return " ".join(clean(r["text"]) for r in instance["reviews"])


def load_spec(name):
    """Pooling/prefix spec of a hub model, or of a fine-tuned checkpoint directory (its encoder_spec.json)."""
    path = Path(name) / "encoder_spec.json"
    return json.loads(path.read_text()) if path.exists() else MODEL_SPECS[name]


def pool(hidden, mask, pooling):
    if pooling == "cls":
        return hidden[:, 0]
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1)


class Encoder:
    def __init__(self, name, device=None, fp16=True, max_length=256):
        self.name = name
        self.spec = load_spec(name)
        self.device = device or get_device()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()
        if fp16 and self.device != "cpu":
            self.model.half()
        self.max_length = max_length

    @torch.no_grad()
    def encode(self, texts, kind, batch_size=64, normalize=True):
        """L2-normalized float32 embeddings; kind is 'query' or 'doc' and selects the prefix."""
        prefix = self.spec["query_prefix" if kind == "query" else "doc_prefix"]
        texts = [prefix + t for t in texts]
        order = np.argsort([-len(t) for t in texts], kind="stable")  # length-sorted batches pad less
        out = np.zeros((len(texts), self.model.config.hidden_size), np.float32)
        for start in range(0, len(texts), batch_size):
            idx = order[start:start + batch_size]
            # Padding to multiples of 64 bounds the number of distinct input shapes; MPS compiles and keeps a
            # graph per shape, and with free-length padding those graphs grew until memory ran out.
            batch = self.tok([texts[i] for i in idx], padding=True, truncation=True, pad_to_multiple_of=64,
                             max_length=self.max_length, return_tensors="pt").to(self.device)
            hidden = self.model(**batch).last_hidden_state
            emb = pool(hidden, batch["attention_mask"], self.spec["pooling"]).float()
            if normalize:
                emb = torch.nn.functional.normalize(emb, dim=-1)
            out[idx] = emb.cpu().numpy()
            if self.device == "mps" and (start // batch_size) % 20 == 19:
                # varying batch shapes otherwise pile up in the MPS allocator cache until it runs out of memory
                torch.mps.empty_cache()
        if self.device == "mps":
            torch.mps.empty_cache()
            print(f"  [mps] encoded {len(texts)} texts, driver memory "
                  f"{torch.mps.driver_allocated_memory() / 2**30:.1f} GiB", flush=True)
        return out
