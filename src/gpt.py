"""GPT-4o mini client for catalog expansion (keywords + one review, or several synthetic reviews per product).

Only product metadata from catalog.json is sent; review text never is. Every request is written to a JSONL log before
it is sent and its response after, so the log holds all prompts, outputs and the total call count (limit: 1,000).
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.openai.com/v1/chat/completions"
MODEL = "gpt-4o-mini"
CALL_LIMIT = 1000

SYSTEM = ("You help build a product search index. For each product you predict the words real customers use when "
          "they review it.")
INSTRUCTIONS = """For each product below, return:
- "keywords": 15 to 25 lowercase words or short phrases that customer reviews of this product would likely contain: \
what people call this kind of product (everyday names and synonyms), what it is used for, who it is for, where or \
when it is used, and the qualities reviewers usually comment on. Prefer terms that are not already in the title.
- "review": one realistic customer review of 30 to 45 words, casual first person, specific to this product.

Return a JSON object {"items": [{"id": "...", "keywords": ["..."], "review": "..."}]} with exactly one entry per \
product, in the same order, with the same ids.

Products:
"""
REVIEW_SYSTEM = "You write realistic customer reviews for products, based only on their catalog metadata."
REVIEW_INSTRUCTIONS = """For each product below, write {n} different realistic customer reviews, as different customers \
would write them on a shopping site: casual first person, 25 to 45 words each, specific to this product. Vary them: \
mention what it is used for, who uses it, how it worked, and what was good or disappointing. Do not copy the title; \
refer to the product the way a buyer would.

Return a JSON object {{"items": [{{"id": "...", "reviews": ["...", ...]}}]}} with exactly one entry per product, in \
the same order, with the same ids, and exactly {n} reviews each.

Products:
"""
FIELD_CHARS = {"title": 200, "store": 40, "features": 400, "description": 300}


def product_block(item):
    lines = [f"id: {item['item_id']}"]
    for field, limit in FIELD_CHARS.items():
        text = " ".join((item.get(field) or "").split())[:limit]
        if text:
            lines.append(f"{field}: {text}")
    return "\n".join(lines)


def build_messages(items):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": INSTRUCTIONS + "\n\n".join(product_block(x) for x in items)}]


def build_review_messages(items, n):
    return [{"role": "system", "content": REVIEW_SYSTEM},
            {"role": "user", "content": REVIEW_INSTRUCTIONS.format(n=n) + "\n\n".join(product_block(x) for x in items)}]


def parse_reviews(text, item_ids, n):
    """{item_id: [review, ...]} for entries of the batch with exactly n non-empty reviews."""
    try:
        entries = json.loads(text)["items"]
    except (ValueError, KeyError, TypeError):
        return {}
    wanted, out = set(item_ids), {}
    for e in entries if isinstance(entries, list) else []:
        if isinstance(e, dict) and e.get("id") in wanted and e["id"] not in out:
            reviews = [str(r).strip() for r in (e.get("reviews") or []) if str(r).strip()]
            if len(reviews) == n:
                out[e["id"]] = reviews
    return out


def parse_items(text, item_ids):
    """{item_id: {"keywords": str, "review": str}} for the entries whose id belongs to the batch."""
    try:
        entries = json.loads(text)["items"]
    except (ValueError, KeyError, TypeError):
        return {}
    wanted, out = set(item_ids), {}
    for e in entries if isinstance(entries, list) else []:
        if isinstance(e, dict) and e.get("id") in wanted and e["id"] not in out:
            kw = e.get("keywords") or []
            kw = ", ".join(str(k) for k in kw) if isinstance(kw, list) else str(kw)
            out[e["id"]] = {"keywords": kw, "review": str(e.get("review") or "")}
    return out


class Client:
    """Chat-completions client that refuses to exceed CALL_LIMIT requests in total across all runs of the log."""

    def __init__(self, log_dir, timeout=300):
        """Every request goes to <log_dir>/prompts.jsonl and its response to <log_dir>/outputs.jsonl (same call number)."""
        self.key = os.environ["OPENAI_API_KEY"]
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.prompt_log, self.output_log = log_dir / "prompts.jsonl", log_dir / "outputs.jsonl"
        self.timeout = timeout
        self.lock = threading.Lock()
        self.calls = sum(1 for _ in self.prompt_log.open()) if self.prompt_log.exists() else 0

    @staticmethod
    def _log(path, record):
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def chat(self, messages, max_tokens=8000):
        """Returns (call number, response text or None). A failed request still counts as a call."""
        body = {"model": MODEL, "messages": messages, "temperature": 0, "seed": 42, "max_tokens": max_tokens,
                "response_format": {"type": "json_object"}}
        with self.lock:
            if self.calls >= CALL_LIMIT:
                raise RuntimeError(f"call limit of {CALL_LIMIT} reached")
            self.calls += 1
            n = self.calls
            self._log(self.prompt_log, {"call": n, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **body})
        req = urllib.request.Request(API, json.dumps(body).encode(), {"Authorization": f"Bearer {self.key}",
                                                                      "Content-Type": "application/json"})
        record = {"call": n}
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                res = json.loads(r.read())
            choice = res["choices"][0]
            record.update(output=choice["message"]["content"], finish_reason=choice["finish_reason"],
                          usage=res.get("usage"), system_fingerprint=res.get("system_fingerprint"))
        except urllib.error.HTTPError as e:
            record.update(output=None, error=f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}")
        except Exception as e:  # timeouts, connection errors, malformed responses
            record.update(output=None, error=f"{type(e).__name__}: {e}")
        with self.lock:
            self._log(self.output_log, record)
        return n, record["output"]
