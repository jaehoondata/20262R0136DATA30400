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
| Zero-shot dense retrieval (`facebook/contriever-msmarco`) and its BM25 hybrid, config `configs/dense.json` | `scripts/run_dense.py` | `outputs/dense_contriever-msmarco/`, `outputs/hybrid/` |
| Bi-encoder fine-tuning of Contriever-msmarco on all 20k train instances (in-batch + hard negatives from the hybrid candidates), config `configs/ft_dense.json` | `scripts/train_dense.py --train_on all` | `outputs/ft_dense/ft_dense_all/` (checkpoints) |
| Candidates from the fine-tuned bi-encoder (epoch 3) and its BM25 hybrid (dense weight 2.0) | `scripts/run_dense.py --model <checkpoint> --name ftall` | `outputs/dense_ftall/`, `outputs/hybrid_ftall/` |
| Cross-encoder reranker (`microsoft/deberta-v3-base`) on all 20k train instances, trained listwise against negatives from the zero-shot hybrid candidates, config `configs/rerank_deberta.json` | `scripts/train_rerank.py --train_on all` | `outputs/rerank/rerank_deberta_all/` (checkpoints) |
| Cross-fitted candidates on all 20k: the train queries are split in two folds, a bi-encoder is trained on each fold, and every query takes its candidates from the model that did not see it | `scripts/crossfit.py split/merge`, `scripts/train_dense.py`, `scripts/run_dense.py` | `outputs/hybrid_cf_all/` |
| Second DeBERTa-v3-base reranker on all 20k, same settings but negatives from the cross-fitted candidates, config `configs/rerank_deberta_cf.json` | `scripts/train_rerank.py --train_on all` | `outputs/rerank/rerank_deberta_cf_all/` |
| Scores of both rerankers (epoch 2) for the top 100 test candidates | `scripts/rerank.py --split test` | `outputs/test_rerank_deberta/`, `outputs/test_rerank_deberta_cf/` (`scores_test.npz`) |
| Ensemble: z-scores of the two rerankers summed 1:1, text score z(sum) + 0.25 z(first stage) (CSV kept as the ablation without dates) | `scripts/ensemble.py` | `outputs/ensemble_final/<studentID>_final.csv` |
| Review-date model added to the ensemble score (weight 0.5; CSV kept as the ablation without metadata) | `scripts/date_rerank.py --meta_weight 0`, `src/dates.py` | `outputs/date_final/<studentID>_final.csv` |
| Review-metadata model added on top (weight 0.4; CSV kept as the ablation with the base rerankers) | `scripts/date_rerank.py --meta_weight 0.4`, `src/meta.py` | `outputs/meta_final/<studentID>_final.csv` |
| DeBERTa-v3-large reranker on all 20k, same data and negatives as the first base reranker (lr 1e-5), config `configs/rerank_deberta_large.json` | `scripts/train_rerank.py --train_on all` | `outputs/rerank/rerank_deberta_large_all/` |
| Scores of the large reranker (epoch 2) for the top 100 test candidates, in resumable blocks of 1,000 queries | `scripts/rerank.py --split test --chunk_size 1000` | `outputs/test_rerank_deberta_large/scores_test.npz` |
| Large reranker alone (text score z(rerank) + 0.25 z(first stage)) + review dates (0.5) + review metadata (0.4); second final Kaggle CSV | `scripts/date_rerank.py` | `outputs/large_final/<studentID>_final.csv` |
| The same + dual softmax over all test queries (temperature 1); final Kaggle CSV | `scripts/date_rerank.py --dual_temperature 1`, `src/dual.py` | `outputs/dual_final/<studentID>_final.csv` |

Steps after the zero-shot hybrid need a CUDA GPU. A training step whose final checkpoint already exists is skipped,
and an interrupted one resumes from its last saved state, so `run_all.sh` can be run again after a stop.
The same scripts with `--train_on train16k` (and `scripts/rerank.py --split dev`, `scripts/ensemble.py --split dev`)
give the dev results used to choose these settings. On one RTX 6000 Ada the whole script takes roughly 60 hours
(about half of it for the large reranker: training about 19 hours, test scores about 13 hours).

Dense encoding runs on CUDA, Apple MPS, or CPU (auto-detected, fp16 on GPU). Inputs are padded to multiples of 64 tokens.

### Pretrained encoders and the Amazon-data rule

A checkpoint is used only if its own model card or paper documents its training data, and that data has no Amazon
data used for retrieval or QA objectives:

| Model | Training data (source) | Used |
|-------|------------------------|------|
| `facebook/contriever-msmarco` | Unsupervised contrastive training on CCNet + Wikipedia, then MS MARCO ([paper](https://arxiv.org/abs/2112.09118)) | yes |
| `sentence-transformers/msmarco-distilbert-base-tas-b` | DistilBERT trained on MS MARCO ([paper](https://arxiv.org/abs/2104.06967)) | compared only |
| `google/electra-base-discriminator` | Replaced-token-detection pre-training only. The released Base model is "ELECTRA-Base++", trained on the XLNet data: Wikipedia, BooksCorpus, ClueWeb, CommonCrawl, Gigaword ([paper](https://arxiv.org/abs/2003.10555) §3.1 and appendix; [repo README](https://github.com/google-research/electra)) | yes (reranker base) |
| `microsoft/deberta-v3-base` | Replaced-token-detection pre-training only. The [model card](https://huggingface.co/microsoft/deberta-v3-base) says it "was trained using the 160GB data as DeBERTa V2": Wikipedia, BookCorpus, OpenWebText, Stories, CC-News ([DeBERTa paper](https://arxiv.org/abs/2006.03654); [DeBERTaV3 paper](https://arxiv.org/abs/2111.09543)) | yes (reranker base) |
| `microsoft/deberta-v3-large` | Same pre-training as the base model: the [model card](https://huggingface.co/microsoft/deberta-v3-large) says it "was trained using the 160GB data as DeBERTa V2" (24 layers, hidden size 1024, 304M backbone parameters); no retrieval or QA fine-tuning | yes (final reranker) |
| `intfloat/e5-*-v2` | not documented (the card only says "larger and more diverse text pair datasets"); ruled out by the TA | no |
| `intfloat/e5-base`, `e5-large` (v1) | [paper](https://arxiv.org/abs/2212.03533) lists the data, but its "Others" subset comes from a collection that also holds Amazon QA | no |
| `sentence-transformers/all-*` | training file list includes `amazon-qa-train-pairs` | no |
| `thenlper/gte-*` | pre-training includes Amazon QA and Amazon reviews | no |
| `BAAI/bge-*-en-v1.5` | English training sources not disclosed | no |

All random seeds (Python, NumPy, PyTorch) are fixed to 42 in `src/utils.py`.

### Review-date model (`src/dates.py`)

A product's reviews cluster in calendar time (the median spread of one product's review dates is 0.69 years, against
3.06 years between products). Each product gets a centre and a spread of review dates with a prior predicted from its
catalog text (TF-IDF + ridge regression, cross-fitted over five groups of products so that train answers are
predicted as blindly as other products). For a product that is a train answer, the dates of its train instance's
reviews sharpen that prior. The candidate's date score is the log-likelihood of the query's five review dates under
this model; the final score is the text score + 0.5 x the date score. Inputs: catalog text, the timestamps and answers
of the train instances, and the timestamps of the query reviews (no review text, no external data). The hyper-parameters
are fitted by maximum likelihood on train; the weight 0.5 was chosen on dev. `scripts/date_rerank.py --split dev`
reports dev for answers that are not train products (exact) and a simulation for answers that are.

### Review-metadata model (`src/meta.py`)

The other review fields also cluster by product: the variance of log(helpful votes + 1) within one product's reviews
is 0.23 of its variance over all reviews (rating 0.66, verified purchase 0.41). Each field is categorical (rating 1-5,
helpful votes in six bins, verified yes/no) with a Dirichlet-multinomial per product. The prior is the train-wide share
of each category with a concentration fitted by maximum likelihood on train; a train-answer product adds the counts of
its train instance's reviews. Products without known reviews therefore all get the same score, so the model mainly
re-ranks the train-answer candidates: it lowers those whose known reviews do not match the query and raises the one
that does. A catalog-text prior as in the date model over-fitted on dev and is not used. The final score adds
0.4 x the metadata score (weight chosen on dev; dev is flat between 0.3 and 0.5). Almost all of the gain comes from
helpful votes. Inputs: the three fields of the train and query reviews and the train answers (no review text).

### Dual softmax (`src/dual.py`)

A product that fits many queries well (a "hub") tends to appear near the top for all of them, although it is the
answer for at most a few. Dual softmax normalises the final scores twice, over each query's candidates and over all
queries that have the product among their candidates, and adds the two log-softmaxes, so a product is pushed down for
the queries it fits less well than other queries do. It uses only the model scores of the test queries (no labels, no
review text); the TA confirmed on 2026-12-08 that this is allowed. Temperature 1 was chosen on dev before the date
and metadata models were added. On dev the effect depends on the case: -0.68%p when the query has five reviews and the
answer is not a train product, +1.08%p in the simulated mix with 40% train answers; on Kaggle public it is +1.03%p.
Both final CSVs (with and without dual softmax) are produced by `run_all.sh`.

### GPT-4o mini usage

All calls go through `src/gpt.py`, which sends product metadata only (title, store, features, description; never
review text) and logs every request and response to `gpt/calls.jsonl` (890 of the 1,000 allowed calls used).
`scripts/gpt_expand.py --mode keywords` produced review-style keywords and one synthetic review for 1,911 products
(`gpt/expansions.jsonl`, 40 calls); `--mode reviews` produced three synthetic reviews for 33,475 products that are not
gold items of the 16k training split (`gpt/synth_reviews.jsonl`, 850 calls). Neither improved dev results
(`scripts/train_dense.py --synthetic`), so the final pipeline does not use them.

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
| Dense zero-shot (Contriever-msmarco) | 0.4328 | 0.7890 | 0.4291 |
| BM25 + dense hybrid (z-score, 1:0.5) | 0.5603 | 0.8688 | 0.5644 |
| Fine-tuned Contriever + BM25 hybrid (1:2), train16k model | 0.6970 | 0.9405 | |

| Reranking (top 100, w = 0.25; dev: train16k models) | dev R@10 | Kaggle public |
|--------|----------|---------------|
| DeBERTa-v3-base reranker | 0.7708 | 0.80551 |
| Ensemble with the cross-fitted reranker | 0.7815 | 0.81800 |
| + review-date model (dev: answers not train products / simulated 40% train answers) | 0.8167 / 0.8345 | 0.87138 |
| + review-metadata model (same two dev cases) | 0.8237 / 0.8427 | 0.88458 |
| DeBERTa-v3-large reranker alone, text only | 0.8070 | |
| Large alone + review dates + review metadata (same two dev cases) | 0.8448 / 0.8607 | 0.89686 |
| + dual softmax, temperature 1 (final pipeline; same two dev cases) | 0.8380 / 0.8715 | 0.90714 |
