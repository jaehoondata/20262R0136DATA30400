import csv
from pathlib import Path

TOP_K = 10
FIELDNAMES = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]


def write_submission(path, query_ids, ranked_item_ids, catalog_ids):
    """Write the Kaggle CSV (best item first) and check it against the dummy baseline's rules."""
    catalog_ids = set(catalog_ids)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDNAMES)
        for qid, ranked in zip(query_ids, ranked_item_ids):
            items = list(ranked[:TOP_K])
            assert len(items) == TOP_K and len(set(items)) == TOP_K, qid
            assert all(i in catalog_ids for i in items), qid
            writer.writerow([qid] + items)

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == FIELDNAMES
    assert [r["query_id"] for r in rows] == list(query_ids)
    return path
