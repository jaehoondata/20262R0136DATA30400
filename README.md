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

```bash
bash run_all.sh <studentID>
```

| Step | Script | Output |
|------|--------|--------|
| Fixed train/dev split (seed 42, 4,000 dev instances) | `scripts/make_split.py` | `splits/split_seed42.json` |
| BM25 retrieval with the tuned config `configs/bm25.json` | `scripts/run_bm25.py` | `outputs/bm25/` (top-200 candidates, metrics, `<studentID>_final.csv`) |
| Zero-shot dense retrieval (`intfloat/e5-large-v2`) and its BM25 hybrid, config `configs/dense.json` | `scripts/run_dense.py` | `outputs/dense_e5-large-v2/`, `outputs/hybrid/` |

Dense encoding runs on CUDA, Apple MPS, or CPU (auto-detected, fp16 on GPU). Inputs are padded to multiples of 64 tokens.

### Pretrained encoders and the Amazon-data rule

Only encoders whose training data contains no Amazon product data are used:

| Model | Training data | Used |
|-------|---------------|------|
| `intfloat/e5-*-v2` | CCPairs (Reddit, StackExchange, Wikipedia, S2ORC, CommonCrawl, news, ...) + MS MARCO, NQ, NLI | yes |
| `facebook/contriever-msmarco` | CCNet + Wikipedia, MS MARCO | compared only |
| `sentence-transformers/msmarco-distilbert-base-tas-b` | MS MARCO | compared only |
| `sentence-transformers/all-*` | training file list includes `amazon-qa-train-pairs` | no |
| `thenlper/gte-*` | pre-training includes Amazon QA and Amazon reviews | no |
| `BAAI/bge-*-en-v1.5` | English training sources not disclosed | no |

All random seeds (Python, NumPy, PyTorch) are fixed to 42 in `src/utils.py`.

### BM25 tuning (optional; its result is already in `configs/bm25.json`)

```bash
python scripts/tune_bm25.py        # round 1: tokenizer, fields, k1/b, field weights, query tf, review aggregation
python scripts/refine_bm25.py      # round 2: log query tf, wider k1/b, per-field b, weights, review-side IDF -> configs/bm25.json
```

`scripts/refine_bm25_idf.py` (round 3) improved dev but not the untuned 16k train instances, so its output is not used.

`scripts/dense_zeroshot.py` compares encoders, catalog fields, ways of combining the five reviews, and hybrid settings
on dev and a held-out check set (logs: `outputs/dense_zeroshot*.tsv`).

## Results

| Method | dev R@10 | dev R@100 | untuned train-16k R@10 |
|--------|----------|-----------|------------------------|
| BM25 (tuned) | 0.5345 | 0.8482 | 0.5361 |
| Dense zero-shot (E5-large-v2) | 0.5733 | 0.8800 | 0.5763 |
| BM25 + dense hybrid (z-score, 1:1) | 0.6188 | 0.8980 | 0.6279 |
