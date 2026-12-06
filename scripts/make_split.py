"""Create the fixed train/dev split of train_gold.json (splits/split_seed42.json)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_json, make_split  # noqa: E402
from src.utils import set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="splits/split_seed42.json")
    args = ap.parse_args()
    set_seed()

    train = load_json(Path(args.data_dir) / "train_gold.json")
    split = make_split(train)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(split, f, indent=0)
    print(f"train={len(split['train'])} dev={len(split['dev'])} -> {args.out}")


if __name__ == "__main__":
    main()
