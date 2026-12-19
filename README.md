# Final Project: Which Product Are These Reviews About?

[![Python 3.9](https://img.shields.io/badge/Python-3.9-blue.svg)](https://www.python.org/)
[![Seed 42](https://img.shields.io/badge/Seed-42-green.svg)](src/utils.py)
[![Kaggle Public Recall@10](https://img.shields.io/badge/Kaggle%20Public%20Recall%4010-0.91157-orange.svg)](#results)
[![Dataset](https://img.shields.io/badge/Dataset-Google%20Drive-34A853.svg)](https://drive.google.com/file/d/1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q/view?usp=sharing)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-Google%20Drive-4285F4.svg)](https://drive.google.com/drive/folders/1SbIhe0Bpq5oxi_yquArmyeSQa4HLT8iI?usp=sharing)

Given five user reviews of a single unidentified product, retrieve the **top 10 most likely products** from a **50,000-item catalog** (evaluated by **Recall@10**).

---

## Table of Contents

- [Pipeline Overview](#pipeline-overview)
- [Results](#results)
- [Setup](#setup)
- [Reproducing the Final Submissions](#reproducing-the-final-submissions)
- [Method Details](#method-details)
- [Ablations & Auxiliary Experiments](#ablations--auxiliary-experiments)
- [Compliance & Verification](#compliance--verification)
- [Repository Structure](#repository-structure)

---

## Pipeline Overview

Our final solution is a four-stage retrieve-and-rerank pipeline that combines lexical/dense text matching, cross-encoder reranking, probabilistic modeling of non-text review signals, and global hubness normalization:

```text
5 User Reviews + 50,000-Item Catalog
  │
  ├─► Stage 1: First-Stage Hybrid Retrieval (Top-100)
  │     Field-weighted BM25 + Fine-tuned Contriever-msmarco (1 : 2.0)
  │
  ├─► Stage 2: Cross-Encoder Reranking
  │     Two DeBERTa-v3-large rerankers (listwise training on all 20k train instances), equal-weight z-score ensemble:
  │       large    : negatives from the zero-shot hybrid
  │       large-cf : negatives from cross-fitted fine-tuned hybrid candidates
  │     Fused with Stage 1 score (w = 0.25)
  │
  ├─► Stage 3: Probabilistic Review-Signal Scoring
  │     + 0.5 × Review-Date Log-Likelihood (catalog prior + train posterior)
  │     + 0.4 × Review-Metadata Log-Likelihood (rating, helpful votes, verified)
  │                                  └─► outputs/large_final/studentID_final.csv (0.89686)
  │
  └─► Stage 4: Global Post-Processing
        Dual Softmax across test queries & candidates (T = 1.0)
                                     ├─► outputs/ens_dual_final/studentID_final.csv  (0.91157, large + large-cf)
                                     └─► outputs/dual_final/studentID_final.csv      (0.90714, large only)
```

---

## Results

All random seeds (Python, NumPy, PyTorch) are fixed to `42` in [`src/utils.py`](src/utils.py). Dev numbers use models trained on the 16k split (`splits/split_seed42.json`, 4,000 dev queries).

### First-Stage Retrieval

| Method | Dev R@10 | Dev R@100 | Untuned Train-16k R@10 | Kaggle Public R@10 |
| :--- | :---: | :---: | :---: | :---: |
| BM25 (tuned) | 0.5345 | 0.8482 | 0.5361 | 0.55040 |
| Dense zero-shot (`facebook/contriever-msmarco`) | 0.4328 | 0.7890 | 0.4291 | 0.43700 |
| BM25 + zero-shot dense hybrid (z-score, `1 : 0.5`) | 0.5603 | 0.8688 | 0.5644 | 0.57679 |
| **Fine-tuned Contriever + BM25 hybrid (`1 : 2.0`)** | **0.6970** | **0.9405** | — | **0.71608** |

### Reranking & Post-Processing (Top-100 Candidates, Stage-1 Weight `w = 0.25`)

For stages using review dates or metadata, Dev R@10 is reported as **`exact / mix40`**: `exact` evaluates queries whose gold item is not a training product, while `mix40` simulates a 40% overlap with training products. This `mix40` is the pooled simulation printed by `scripts/date_rerank.py --split dev`: the "every answer is a training product" pool and the "no answer is a training product" pool are scored (and dual-softmax normalised) separately and then mixed 40/60 per query, which favours dual softmax. The report additionally uses a product-consistent version (40% of the dev answers get a known history, fixed per product, and all queries are normalised together); `exact` numbers are identical in both.

| Method | Dev R@10 (`exact / mix40`) | Kaggle Public R@10 |
| :--- | :---: | :---: |
| `DeBERTa-v3-base` reranker | 0.7708 | 0.80551 |
| + Cross-fitted `DeBERTa-v3-base` ensemble | 0.7815 | 0.81800 |
| + Review-date model | 0.8167 / 0.8345 | 0.87138 |
| + Review-metadata model | 0.8237 / 0.8427 | 0.88458 |
| `DeBERTa-v3-large` reranker (text only) | 0.8070 | — |
| `DeBERTa-v3-large` + review dates + review metadata | 0.8448 / 0.8607 | 0.89686 |
| + Dual softmax (`T = 1.0`) | 0.8380 / 0.8715 | 0.90714 |
| **+ Cross-fitted `DeBERTa-v3-large` ensemble (`1 : 1`, Final Pipeline)** | **0.8452 / 0.8756** | **0.91157** |

The large-cf ensemble was judged on dev with a rule fixed before its results (gain over the single large pipeline with a 95% paired-bootstrap lower bound above 0 and positive on both dev halves): `+0.73%p` `[+0.22, +1.23]` on `exact`, still significant after a Holm correction over the five tests run that day. Its gain comes only from queries whose answer is not a training product (`mix40` `+0.41%p`); Kaggle Public moved by `+0.44%p`.

---

## Setup

### 1. Environment

```bash
conda create -n data304 python=3.9 -y
conda activate data304
pip install -r requirements.txt
```

Dense encoding automatically selects CUDA, Apple MPS, or CPU (using `fp16` on GPU, with inputs padded to multiples of 64 tokens). Full neural training and test reranking (Steps 4–7 and 10–12) require a CUDA GPU.

### 2. Data Placement

The four provided dataset files (~191 MB total) are included in this repository under `data/`, so no separate download is needed after cloning. They are unmodified copies of the files on the [course Google Drive](https://drive.google.com/file/d/1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q/view?usp=sharing):

```text
data/
├── catalog.json
├── train_gold.json
├── test_queries.json
└── category_taxonomy.txt
```

---

## Reproducing the Final Submissions

Everything in the final pipeline is orchestrated by a single resumable script with three modes:

```bash
bash run_all.sh              # = fast (default)
bash run_all.sh fast         # CPU, < 1 min
bash run_all.sh checkpoint   # CUDA GPU, ~29 hrs
bash run_all.sh full         # CUDA GPU, ~68 hrs
```

Trained checkpoints and cached test reranker scores are hosted on **[Google Drive](https://drive.google.com/drive/folders/1SbIhe0Bpq5oxi_yquArmyeSQa4HLT8iI?usp=sharing)**. Download the whole folder and merge its `outputs/` into this repository's `outputs/` (layout in [`outputs/README.md`](outputs/README.md)); each mode uses only the files it needs:

| Mode | Uses from Google Drive | Hardware | Est. Runtime | Steps Executed | Final CSVs |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **`fast`** (default) | `outputs/test_rerank_deberta_large/scores_test.npz`<br>`outputs/test_rerank_deberta_large_cf/scores_test.npz` | CPU | **< 1 min** | 8–9, 13 | `outputs/{ens_dual,dual,large}_final/` |
| **`checkpoint`** | `outputs/ft_dense/ft_dense_all/epoch3/`<br>`outputs/rerank/rerank_deberta_large_all/epoch2/`<br>`outputs/rerank/rerank_deberta_large_cf_all/epoch2/` | 1× RTX 6000 Ada | **~29 hrs** | 1–3, 5, 7–9, 12–13 | `outputs/checkpoint/{ens_dual,dual,large}_final/` |
| **`full`** | *(nothing)* | 1× RTX 6000 Ada | **~68 hrs** | 1–13 | `outputs/full/{ens_dual,dual,large}_final/` |

- Each mode writes to its own folder, so the downloaded scores never replace the scores a heavier mode recomputes, and the modes never overwrite each other's results. A missing required file stops the script with the path to download.
- The two final Kaggle submissions are `ens_dual_final` (large + large-cf) and `dual_final` (large only); `large_final` is the ablation without dual softmax.
- `fast` reproduces the submitted CSVs byte-for-byte. `checkpoint` and `full` recompute on the GPU, so small floating-point differences between GPUs can change a few rankings.
- An optional second argument sets the CSV file name `<name>_final.csv` (e.g. `bash run_all.sh fast myname`); the default is `studentID`. It does not change any result.

> **Resume & Auto-Skip:** Within a mode, any step whose final artifact already exists is skipped, and interrupted training or test scoring resumes from its last saved state. You can safely re-run the same command after any interruption.

### Step-by-Step Pipeline (`run_all.sh`)

Steps 1–7 and 10–12 run only in `checkpoint` and `full` mode (4, 6, 10, and 11 only in `full`); the script runs them in the order 1–7, 10–12, 8–9, 13. Output paths of steps 7–9 and 12–13 are relative to `outputs/` in `fast` mode, `outputs/checkpoint/` in `checkpoint` mode, and `outputs/full/` in `full` mode.

| Step | Description | Script / Config | Output |
| :---: | :--- | :--- | :--- |
| 1 | Fixed train/dev split (seed `42`, 4,000 dev queries) | `scripts/make_split.py` | `splits/split_seed42.json` |
| 2 | Field-weighted BM25 retrieval (top-200) | `scripts/run_bm25.py`<br>`configs/bm25.json` | `outputs/bm25/` |
| 3 | Zero-shot `contriever-msmarco` + BM25 hybrid (training negatives) | `scripts/run_dense.py`<br>`configs/dense.json` | `outputs/dense_contriever-msmarco/`<br>`outputs/hybrid/` |
| 4 | Fine-tune Contriever bi-encoder on all 20k train instances (~1h; `full` only) | `scripts/train_dense.py --train_on all`<br>`configs/ft_dense.json` | `outputs/full/ft_dense_all/` |
| 5 | Fine-tuned bi-encoder (epoch 3) + BM25 hybrid (`w_dense = 2.0`) | `scripts/run_dense.py --name ftall` (`ftall_full` in `full`) | `outputs/hybrid_ftall/` (`outputs/hybrid_ftall_full/`) |
| 6 | Listwise `DeBERTa-v3-large` reranker on all 20k (`lr = 1e-5`, ~19h; `full` only) | `scripts/train_rerank.py --train_on all`<br>`configs/rerank_deberta_large.json` | `outputs/full/rerank_deberta_large_all/` |
| 7 | Score top-100 test candidates in resumable 1,000-query chunks (~13h) | `scripts/rerank.py --split test --chunk_size 1000` | `test_rerank_deberta_large/scores_test.npz` |
| 8 | Add review-date (`0.5`) + review-metadata (`0.4`) scores | `scripts/date_rerank.py` | `large_final/studentID_final.csv` |
| 9 | Apply dual softmax (`T = 1.0`) over all test queries | `scripts/date_rerank.py --dual_temperature 1`<br>`src/dual.py` | **`dual_final/studentID_final.csv`** |
| 10 | Cross-fitted candidates on all 20k: two bi-encoders, each trained on one half and applied to the other (~30 min; `full` only) | `scripts/crossfit.py`<br>`scripts/train_dense.py`, `scripts/run_dense.py` | `outputs/full/ft_dense/cf_all_f{0,1}/`<br>`outputs/hybrid_cf_all/` |
| 11 | Second `DeBERTa-v3-large` reranker ("large-cf") on all 20k, negatives from step 10 (same settings as step 6, ~19h; `full` only) | `scripts/train_rerank.py --train_on all`<br>`configs/rerank_deberta_large_cf.json` | `outputs/full/rerank_deberta_large_cf_all/` |
| 12 | Score the same top-100 test candidates with large-cf (~16h) | `scripts/rerank.py --split test --chunk_size 1000` | `test_rerank_deberta_large_cf/scores_test.npz` |
| 13 | Equal-weight z-score ensemble of steps 7 and 12 + dates + metadata + dual softmax | `scripts/date_rerank.py --scores <large> <large-cf> --dual_temperature 1` | **`ens_dual_final/studentID_final.csv`** |

> **Shared cross-fit candidates:** Step 10 writes `outputs/hybrid_cf_all/`, the same path as `run_ablations.sh` step A2. Delete it before a `full` run if you ran the ablations with the downloaded fold checkpoints and want `full` to rebuild it from scratch.

> **Dev Evaluation:** Running the same training and scoring scripts with `--train_on train16k` and `--split dev` (`scripts/rerank.py --split dev`, `scripts/date_rerank.py --split dev`) reproduces the dev metrics used for hyperparameter selection.

---

## Method Details

### 1. Review-Date Model (`src/dates.py`)
- **Motivation:** Reviews for the same product cluster tightly in calendar time (median within-product spread is `0.69` years vs. `3.06` years between products).
- **Model:** Each product has a review-date center and spread initialized from a catalog-text prior (TF-IDF + ridge regression, 5-fold cross-fitted over products so training answers are predicted out-of-fold). For products appearing in `train_gold.json`, their known training review timestamps sharpen the prior into a posterior.
- **Scoring:** Adds `0.5 × log p(query timestamps | candidate)` to the text score (hyperparameters fitted via MLE on train; weight `0.5` chosen on dev).
- **Inputs:** Catalog text, training timestamps & labels, and query timestamps (no review text, no external data).

### 2. Review-Metadata Model (`src/meta.py`)
- **Motivation:** Non-text review fields also cluster by product—within-product variance is `0.23×` overall variance for `log(helpful_vote + 1)`, `0.66×` for `rating`, and `0.41×` for `verified_purchase`.
- **Model:** Models each field categorically (`rating` 1–5, `helpful_vote` in 6 bins, `verified_purchase` yes/no) with a per-product Dirichlet-multinomial distribution. The prior uses train-wide category shares with MLE-fitted concentration; training-answer products update the prior with their observed counts. (A catalog-text prior overfit on dev and was omitted.)
- **Scoring:** Adds `0.4 × log p(query metadata | candidate)` (weight chosen on dev; stable in `[0.3, 0.5]`). Most of the gain comes from `helpful_vote`.
- **Inputs:** `rating`, `helpful_vote`, `verified_purchase` of train/query reviews and train labels (no review text).

### 3. Dual Softmax Post-Processing (`src/dual.py`)
- **Motivation:** Generic "hub" products score highly across many queries even though each product matches at most a few queries.
- **Model:** Normalizes the Stage-3 candidate scores twice—row-wise over each query's candidates and column-wise over all queries containing that candidate—and sums the two log-softmaxes with temperature `T = 1.0` (chosen on dev prior to date/metadata modeling).
- **Effect & Compliance:** Uses only model scores on test queries (no labels, no review text; confirmed allowed by TA on 2026-12-08). Effect on dev is `-0.68%p` (`exact`) and `+1.08%p` (`mix40`), and `+1.03%p` on Kaggle Public LB. The CSV without dual softmax (`large_final`) is still generated by `run_all.sh` as an ablation.

### 4. Cross-Fitted Reranker Ensemble (`configs/rerank_deberta_large_cf.json`)
- **Motivation:** The first large reranker draws its training negatives from the zero-shot hybrid, which ranks the gold item lower than the fine-tuned hybrid used at test time. A second reranker trained on harder, test-like negatives makes different errors.
- **Model:** Same `DeBERTa-v3-large` settings as the first reranker; only the negatives change. They come from cross-fitted fine-tuned hybrid candidates (`scripts/crossfit.py`): each training query's candidates are produced by a bi-encoder trained on the other half of the train set, so no query's negatives come from a model that saw it.
- **Scoring:** `z(z(large) + z(large-cf)) + 0.25 × z(first stage)`, then dates, metadata, and dual softmax exactly as above. The `1 : 1` weight was fixed in advance, not tuned.

---

## Ablations & Auxiliary Experiments

### Base Reranker & Cross-Fitted Ensemble (`run_ablations.sh`)
The intermediate `DeBERTa-v3-base` + cross-fitted ensemble ablations are kept in a separate script so `run_all.sh` stays focused on the final pipeline:

```bash
bash run_ablations.sh
```

Requires the candidates written by `bash run_all.sh checkpoint`. It trains two `DeBERTa-v3-base` rerankers (`configs/rerank_deberta.json` and `configs/rerank_deberta_cf.json` via `scripts/crossfit.py`) and writes `outputs/ensemble_final/`, `outputs/date_final/`, and `outputs/meta_final/` (~30 hours on 1× RTX 6000 Ada).
To skip training, download `outputs/rerank/rerank_deberta_all/epoch2/`, `outputs/rerank/rerank_deberta_cf_all/epoch2/`, and `outputs/ft_dense/cf_all_f{0,1}/epoch3/` from the [Google Drive folder](https://drive.google.com/drive/folders/1SbIhe0Bpq5oxi_yquArmyeSQa4HLT8iI?usp=sharing); only candidate generation and test scoring then run.

### BM25 & Zero-Shot Dense Tuning (Optional)
The tuned BM25 configuration is already saved in `configs/bm25.json`. To re-run the tuning sweeps:

```bash
python scripts/tune_bm25.py      # Round 1: tokenizer, fields, k1/b, field weights, query tf, review aggregation
python scripts/refine_bm25.py    # Round 2: log query tf, per-field b, weights, review-side IDF -> configs/bm25.json
```

- `scripts/refine_bm25_idf.py` (Round 3) improved dev but not the untuned 16k train split, so it is not used.
- `scripts/dense_zeroshot.py` compares zero-shot encoders, catalog field combinations, review aggregation strategies, and hybrid weights on dev and a held-out check set (`outputs/dense_zeroshot*.tsv`).

### Train-Gold Penalty (Not Used)
`scripts/postprocess.py` (`src/postprocess.py`) lowers the scores of products that are answers in `train_gold.json`. It improved the dev simulation but dropped Kaggle Public Recall@10 from `0.71608` to `0.53610`, because many test answers are training products, so it is not part of the final pipeline. The code is kept as a record of this negative result.

---

## Compliance & Verification

### Pretrained Model Eligibility (No Amazon Retrieval/QA Fine-Tuning)

We only use checkpoints whose official model card or paper documents their training data and confirms no Amazon data was used for retrieval or QA objectives:

| Model | Documented Training Data & Source | Status |
| :--- | :--- | :--- |
| `facebook/contriever-msmarco` | Unsupervised contrastive pre-training on CCNet + Wikipedia, then MS MARCO ([paper](https://arxiv.org/abs/2112.09118)) | **Used (Stage 1)** |
| `microsoft/deberta-v3-large` | Replaced-token-detection pre-training on 160GB DeBERTa V2 corpus (Wikipedia, BookCorpus, OpenWebText, Stories, CC-News; 24L/1024H, 304M backbone; no retrieval/QA fine-tuning) ([model card](https://huggingface.co/microsoft/deberta-v3-large), [DeBERTa](https://arxiv.org/abs/2006.03654), [DeBERTaV3](https://arxiv.org/abs/2111.09543)) | **Used (Final Reranker)** |
| `microsoft/deberta-v3-base` | Same 160GB RTD pre-training as `large`; no retrieval/QA fine-tuning ([model card](https://huggingface.co/microsoft/deberta-v3-base)) | Used (Base Ablation) |
| `google/electra-base-discriminator` | RTD pre-training on XLNet data (Wikipedia, BooksCorpus, ClueWeb, CommonCrawl, Gigaword) ([paper](https://arxiv.org/abs/2003.10555), [repo](https://github.com/google-research/electra)) | Compared only |
| `sentence-transformers/msmarco-distilbert-base-tas-b` | DistilBERT trained on MS MARCO ([paper](https://arxiv.org/abs/2104.06967)) | Compared only |
| `intfloat/e5-*-v2` | Training pair sources not disclosed; ruled out by TA | Excluded |
| `intfloat/e5-base`, `e5-large` (v1) | "Others" subset ([paper](https://arxiv.org/abs/2212.03533)) draws from a collection containing Amazon QA | Excluded |
| `sentence-transformers/all-*` | Training list includes `amazon-qa-train-pairs` | Excluded |
| `thenlper/gte-*` | Pre-training includes Amazon QA and Amazon reviews | Excluded |
| `BAAI/bge-*-en-v1.5` | English training sources not disclosed | Excluded |

### GPT-4o mini Usage Log

- **Total API calls:** `890 / 1,000` allowed calls, routed exclusively through [`src/gpt.py`](src/gpt.py).
- **Privacy guarantee:** Only **product catalog metadata** (`title`, `store`, `features`, `description`) was sent—**never review text**.
- **Full prompt/output logs (separate files):** every request in [`gpt/prompts.jsonl`](gpt/prompts.jsonl), its response in [`gpt/outputs.jsonl`](gpt/outputs.jsonl), matched by the `call` number (890 each).
  - `scripts/gpt_expand.py --mode keywords`: review-style keywords + 1 synthetic review for 1,911 products (`gpt/expansions.jsonl`, 40 calls).
  - `scripts/gpt_expand.py --mode reviews`: 3 synthetic reviews for 33,475 non-train16k products (`gpt/synth_reviews.jsonl`, 850 calls).
- **Final pipeline usage:** Neither synthetic expansion improved dev Recall@10 (`scripts/train_dense.py --synthetic`), so **no GPT outputs are used in the final pipeline**.

---

## Repository Structure

```text
.
├── run_all.sh               # End-to-end reproduction of the final pipeline (Steps 1–13)
├── run_ablations.sh         # DeBERTa-v3-base + cross-fitted ensemble ablations
├── requirements.txt         # Python dependencies
├── configs/                 # JSON configs for BM25, bi-encoder, and cross-encoder runs
├── src/
│   ├── bm25.py              # Field-weighted BM25 index and scoring
│   ├── dense.py             # Bi-encoder encoding and dense retrieval
│   ├── finetune.py          # Contrastive bi-encoder fine-tuning with hard negatives
│   ├── rerank.py            # Listwise cross-encoder training and chunked inference
│   ├── dates.py             # Catalog-prior + train-posterior review-date model
│   ├── meta.py              # Dirichlet-multinomial review-metadata model
│   ├── dual.py              # Dual softmax post-processing
│   ├── fusion.py            # Z-score / linear score fusion utilities
│   ├── postprocess.py       # Train-gold penalty (negative result, not used)
│   ├── data.py, text.py     # Dataset loading and text formatting
│   ├── evaluate.py, submission.py, utils.py  # Metrics, CSV export, seed=42
│   └── gpt.py               # Logged GPT-4o mini client (catalog metadata only)
├── scripts/                 # CLI entry points invoked by run_all.sh & run_ablations.sh
├── splits/                  # Fixed train/dev split (seed 42)
├── outputs/                 # Generated outputs & checkpoint placement guide (see outputs/README.md)
└── gpt/                     # Logged GPT-4o mini prompts, responses, and synthetic outputs
```
