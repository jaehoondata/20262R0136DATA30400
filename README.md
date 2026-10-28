# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of one product, retrieve the 10 most likely products from a 50,000-item catalog (metric: Recall@10).

## Setup

```bash
conda create -n data304 python=3.9 -y
conda activate data304
pip install -r requirements.txt
```

Put the provided files in `data/`:

```
data/catalog.json
data/train_gold.json
data/test_queries.json
data/category_taxonomy.txt
```

## Reproduce

| Step | Script | Output |
|------|--------|--------|
| Fixed train/dev split (seed 42, 4,000 dev instances) | `scripts/make_split.py` | `splits/split_seed42.json` |

All random seeds (Python, NumPy, PyTorch) are fixed to 42 in `src/utils.py`.
