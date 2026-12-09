# Final Project: Which Product Are These Reviews About?

[![Python 3.9](https://img.shields.io/badge/Python-3.9-blue.svg)](https://www.python.org/)
[![Seed 42](https://img.shields.io/badge/Seed-42-green.svg)](src/utils.py)
[![Kaggle Public Recall@10](https://img.shields.io/badge/Kaggle%20Public%20Recall%4010-0.90714-orange.svg)](#results)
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
  │     DeBERTa-v3-large (listwise training on all 20k train instances)
  │     Fused with Stage 1 score (w = 0.25)
  │
  ├─► Stage 3: Probabilistic Review-Signal Scoring
  │     + 0.5 × Review-Date Log-Likelihood (catalog prior + train posterior)
  │     + 0.4 × Review-Metadata Log-Likelihood (rating, helpful votes, verified)
  │                                  └─► outputs/large_final/<studentID>_final.csv (0.89686)
  │
  └─► Stage 4: Global Post-Processing
        Dual Softmax across test queries & candidates (T = 1.0)
                                     └─► outputs/dual_final/<studentID>_final.csv  (0.90714)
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

For stages using review dates or metadata, Dev R@10 is reported as **`exact / mix40`**: `exact` evaluates queries whose gold item is not a training product, while `mix40` simulates a 40% overlap with training products.

| Method | Dev R@10 (`exact / mix40`) | Kaggle Public R@10 |
| :--- | :---: | :---: |
| `DeBERTa-v3-base` reranker | 0.7708 | 0.80551 |
| + Cross-fitted `DeBERTa-v3-base` ensemble | 0.7815 | 0.81800 |
| + Review-date model | 0.8167 / 0.8345 | 0.87138 |
| + Review-metadata model | 0.8237 / 0.8427 | 0.88458 |
| `DeBERTa-v3-large` reranker (text only) | 0.8070 | — |
| `DeBERTa-v3-large` + review dates + review metadata | 0.8448 / 0.8607 | 0.89686 |
| **+ Dual softmax (`T = 1.0`, Final Pipeline)** | **0.8380 / 0.8715** | **0.90714** |

---

## Setup

### 1. Environment

```bash
conda create -n data304 python=3.9 -y
conda activate data304
pip install -r requirements.txt
```

Dense encoding automatically selects CUDA, Apple MPS, or CPU (using `fp16` on GPU, with inputs padded to multiples of 64 tokens). Full neural training and test reranking (Steps 4–7) require a CUDA GPU.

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

Everything in the final pipeline is orchestrated by a single resumable script:

```bash
bash run_all.sh <studentID>
```

> **Resume & Auto-Skip:** Any step whose final artifact already exists is automatically skipped, and interrupted training resumes from its last saved checkpoint. You can safely re-run `run_all.sh` after any interruption.

### Reproduction Modes (Using Pretrained Checkpoints on Google Drive)

Trained checkpoints and cached test reranker scores are hosted on **[Google Drive](https://drive.google.com/drive/folders/1SbIhe0Bpq5oxi_yquArmyeSQa4HLT8iI?usp=sharing)**. Depending on your available compute, choose one of three reproduction paths:

| Mode | Required Files from Google Drive | Hardware | Est. Runtime | Steps Executed |
| :--- | :--- | :--- | :---: | :--- |
| **Fast (Post-processing only)** | `outputs/test_rerank_deberta_large/scores_test.npz` | CPU | **< 1 min** | Steps 8–9 |
| **Inference from Checkpoints** | `outputs/ft_dense/ft_dense_all/epoch3/`<br>`outputs/rerank/rerank_deberta_large_all/epoch2/` | 1× RTX 6000 Ada | **~13 hrs** | Steps 1–3, 5, 7–9 |
| **Full Training from Scratch** | *(None)* | 1× RTX 6000 Ada | **~33 hrs** | Steps 1–9 |

For the **Fast** or **Inference** mode, download the corresponding files from the [Google Drive folder](https://drive.google.com/drive/folders/1SbIhe0Bpq5oxi_yquArmyeSQa4HLT8iI?usp=sharing) and place them into `outputs/` with the exact structure below (see also [`outputs/README.md`](outputs/README.md)):

```text
outputs/
├── ft_dense/
│   └── ft_dense_all/
│       └── epoch3/                     # Fine-tuned Contriever checkpoint (Inference mode)
├── rerank/
│   └── rerank_deberta_large_all/
│       └── epoch2/                     # DeBERTa-v3-large checkpoint (Inference mode)
└── test_rerank_deberta_large/
    └── scores_test.npz                 # Cached test reranker scores (Fast CPU mode)
```

Then run `bash run_all.sh <studentID>`.

### Step-by-Step Pipeline (`run_all.sh`)

| Step | Description | Script / Config | Output |
| :---: | :--- | :--- | :--- |
| 1 | Fixed train/dev split (seed `42`, 4,000 dev queries) | `scripts/make_split.py` | `splits/split_seed42.json` |
| 2 | Field-weighted BM25 retrieval (top-200) | `scripts/run_bm25.py`<br>`configs/bm25.json` | `outputs/bm25/` |
| 3 | Zero-shot `contriever-msmarco` + BM25 hybrid (training negatives) | `scripts/run_dense.py`<br>`configs/dense.json` | `outputs/dense_contriever-msmarco/`<br>`outputs/hybrid/` |
| 4 | Fine-tune Contriever bi-encoder on all 20k train instances (~1h) | `scripts/train_dense.py --train_on all`<br>`configs/ft_dense.json` | `outputs/ft_dense/ft_dense_all/` |
| 5 | Fine-tuned bi-encoder (epoch 3) + BM25 hybrid (`w_dense = 2.0`) | `scripts/run_dense.py --name ftall` | `outputs/dense_ftall/`<br>`outputs/hybrid_ftall/` |
| 6 | Listwise `DeBERTa-v3-large` reranker on all 20k (`lr = 1e-5`, ~19h) | `scripts/train_rerank.py --train_on all`<br>`configs/rerank_deberta_large.json` | `outputs/rerank/rerank_deberta_large_all/` |
| 7 | Score top-100 test candidates in resumable 1,000-query chunks (~13h) | `scripts/rerank.py --split test --chunk_size 1000` | `outputs/test_rerank_deberta_large/scores_test.npz` |
| 8 | Add review-date (`0.5`) + review-metadata (`0.4`) scores | `scripts/date_rerank.py` | `outputs/large_final/<studentID>_final.csv` |
| 9 | Apply dual softmax (`T = 1.0`) over all test queries | `scripts/date_rerank.py --dual_temperature 1`<br>`src/dual.py` | **`outputs/dual_final/<studentID>_final.csv`** |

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
- **Effect & Compliance:** Uses only model scores on test queries (no labels, no review text; confirmed allowed by TA on 2026-12-08). Effect on dev is `-0.68%p` (`exact`) and `+1.08%p` (`mix40`), and `+1.03%p` on Kaggle Public LB. Both final CSVs (with and without dual softmax) are generated by `run_all.sh`.

---

## Ablations & Auxiliary Experiments

### Base Reranker & Cross-Fitted Ensemble (`run_ablations.sh`)
The intermediate `DeBERTa-v3-base` + cross-fitted ensemble ablations are kept in a separate script so `run_all.sh` stays focused on the final pipeline:

```bash
bash run_ablations.sh <studentID>
```

Requires outputs from Steps 1–5 of `run_all.sh`. It trains two `DeBERTa-v3-base` rerankers (`configs/rerank_deberta.json` and `configs/rerank_deberta_cf.json` via `scripts/crossfit.py`) and writes `outputs/ensemble_final/`, `outputs/date_final/`, and `outputs/meta_final/` (~30 hours on 1× RTX 6000 Ada).
To skip training, download `outputs/rerank/rerank_deberta_all/epoch2/`, `outputs/rerank/rerank_deberta_cf_all/epoch2/`, and `outputs/ft_dense/cf_all_f{0,1}/epoch3/` from the [Google Drive folder](https://drive.google.com/drive/folders/1SbIhe0Bpq5oxi_yquArmyeSQa4HLT8iI?usp=sharing); only candidate generation and test scoring then run.

### BM25 & Zero-Shot Dense Tuning (Optional)
The tuned BM25 configuration is already saved in `configs/bm25.json`. To re-run the tuning sweeps:

```bash
python scripts/tune_bm25.py      # Round 1: tokenizer, fields, k1/b, field weights, query tf, review aggregation
python scripts/refine_bm25.py    # Round 2: log query tf, per-field b, weights, review-side IDF -> configs/bm25.json
```

- `scripts/refine_bm25_idf.py` (Round 3) improved dev but not the untuned 16k train split, so it is not used.
- `scripts/dense_zeroshot.py` compares zero-shot encoders, catalog field combinations, review aggregation strategies, and hybrid weights on dev and a held-out check set (`outputs/dense_zeroshot*.tsv`).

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
- **Full prompt/output logs:** Recorded in [`gpt/calls.jsonl`](gpt/calls.jsonl).
  - `scripts/gpt_expand.py --mode keywords`: review-style keywords + 1 synthetic review for 1,911 products (`gpt/expansions.jsonl`, 40 calls).
  - `scripts/gpt_expand.py --mode reviews`: 3 synthetic reviews for 33,475 non-train16k products (`gpt/synth_reviews.jsonl`, 850 calls).
- **Final pipeline usage:** Neither synthetic expansion improved dev Recall@10 (`scripts/train_dense.py --synthetic`), so **no GPT outputs are used in the final pipeline**.

---

## Repository Structure

```text
.
├── run_all.sh               # End-to-end reproduction of the final pipeline (Steps 1–9)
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
│   ├── data.py, text.py     # Dataset loading and text formatting
│   ├── evaluate.py, submission.py, utils.py  # Metrics, CSV export, seed=42
│   └── gpt.py               # Logged GPT-4o mini client (catalog metadata only)
├── scripts/                 # CLI entry points invoked by run_all.sh & run_ablations.sh
├── splits/                  # Fixed train/dev split (seed 42)
├── outputs/                 # Generated outputs & checkpoint placement guide (see outputs/README.md)
└── gpt/                     # Logged GPT-4o mini prompts, responses, and synthetic outputs
```
