import json
import random
from pathlib import Path

from .utils import SEED

CATALOG_FIELDS = ("title", "store", "features", "description")
N_DEV = 4000


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_all(data_dir):
    data_dir = Path(data_dir)
    catalog = load_json(data_dir / "catalog.json")
    train = load_json(data_dir / "train_gold.json")
    test = load_json(data_dir / "test_queries.json")
    assert len(catalog) == 50_000 and len(train) == 20_000 and len(test) == 19_858
    return catalog, train, test


def make_split(train, n_dev=N_DEV, seed=SEED):
    """Shuffle train query ids with a fixed seed and hold out n_dev of them as dev."""
    ids = sorted(x["query_id"] for x in train)
    random.Random(seed).shuffle(ids)
    return {"train": sorted(ids[n_dev:]), "dev": sorted(ids[:n_dev])}


def load_split(train, split_path):
    split = load_json(split_path)
    by_id = {x["query_id"]: x for x in train}
    return [by_id[q] for q in split["train"]], [by_id[q] for q in split["dev"]]
