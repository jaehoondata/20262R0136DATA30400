"""Expand catalog items with GPT-4o mini, sending product metadata only.

--mode keywords: review-style keywords and one synthetic review per product (gpt/expansions.jsonl).
--mode reviews: --n_reviews synthetic reviews per product (gpt/synth_reviews.jsonl), used as extra training pairs.
Requests go to gpt/prompts.jsonl and responses to gpt/outputs.jsonl (matched by call number), parsed
results to gpt/expansions.jsonl. Items already in the expansions file are skipped, so a rerun never repeats a successful call.
The first batch runs alone; if its response cannot be parsed, nothing else is sent.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_json  # noqa: E402
from src.gpt import CALL_LIMIT, Client, build_messages, build_review_messages, parse_items, parse_reviews  # noqa: E402
from src.utils import set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--item_ids", help="file with one item_id per line (default: the whole catalog, in order)")
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_calls", type=int, required=True, help="most requests this run may send")
    ap.add_argument("--log_dir", default="gpt", help="prompts.jsonl and outputs.jsonl go here")
    ap.add_argument("--out", help="default: gpt/expansions.jsonl (keywords) or gpt/synth_reviews.jsonl (reviews)")
    ap.add_argument("--mode", choices=("keywords", "reviews"), default="keywords")
    ap.add_argument("--n_reviews", type=int, default=3)
    ap.add_argument("--max_tokens", type=int, default=8000)
    args = ap.parse_args()
    set_seed()

    catalog = load_json(Path(args.data_dir) / "catalog.json")
    by_id = {c["item_id"]: c for c in catalog}
    ids = Path(args.item_ids).read_text().split() if args.item_ids else [c["item_id"] for c in catalog]
    out = Path(args.out or ("gpt/expansions.jsonl" if args.mode == "keywords" else "gpt/synth_reviews.jsonl"))
    done = {json.loads(line)["item_id"] for line in out.open()} if out.exists() else set()
    todo = [i for i in ids if i not in done]
    batches = [todo[s:s + args.batch] for s in range(0, len(todo), args.batch)][:args.max_calls]
    client = Client(args.log_dir)
    print(f"{len(done)} items done, {len(todo)} to do | sending {len(batches)} calls "
          f"({client.calls}/{CALL_LIMIT} used so far)", flush=True)

    def run(batch):
        items = [by_id[i] for i in batch]
        if args.mode == "keywords":
            n, text = client.chat(build_messages(items), args.max_tokens)
            parsed = parse_items(text, batch) if text else {}
        else:
            n, text = client.chat(build_review_messages(items, args.n_reviews), args.max_tokens)
            parsed = {i: {"reviews": r} for i, r in (parse_reviews(text, batch, args.n_reviews) if text else {}).items()}
        with client.lock, out.open("a", encoding="utf-8") as f:
            for i in batch:
                if i in parsed:
                    f.write(json.dumps({"item_id": i, "call": n, **parsed[i]}, ensure_ascii=False) + "\n")
        print(f"call {n}: {len(parsed)}/{len(batch)} items parsed", flush=True)
        return len(parsed)

    if not batches:
        return
    if run(batches[0]) == 0:
        sys.exit("first call returned nothing usable; stopped")
    with ThreadPoolExecutor(args.workers) as pool:
        got = list(pool.map(run, batches[1:]))
    print(f"finished: {client.calls}/{CALL_LIMIT} calls used in total, "
          f"{sum(got)} + first batch items written to {out}", flush=True)


if __name__ == "__main__":
    main()
