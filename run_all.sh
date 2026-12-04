#!/usr/bin/env bash
# Reproduce the full pipeline. Usage: bash run_all.sh [studentID] [data_dir]
# Without an argument, the ID is read from the git-ignored file .student_id, else "studentID" is used.
#
# Steps 1-3 run on CPU or GPU. Steps 4-7 train and apply neural models and need a CUDA GPU
# (training plus test reranking take roughly 16 hours on one RTX 6000 Ada; see README). Each training step
# resumes from its last saved state, and a step whose final output already exists is skipped, so the script can
# simply be run again after an interruption.
set -euo pipefail
cd "$(dirname "$0")"

STUDENT_ID="${1:-$(cat .student_id 2>/dev/null || echo studentID)}"
DATA_DIR="${2:-data}"

# Settings chosen on the dev split (see README "Results")
DENSE_EPOCH=3          # bi-encoder checkpoint used for the final candidates
HYBRID_WEIGHT=2.0      # dense weight in the BM25 + fine-tuned dense hybrid
RERANK_EPOCH=2         # reranker checkpoint
RERANK_K=100           # candidates reranked per query
RERANK_WEIGHT=0.25     # first-stage weight in the final fusion

# step <name> <output that marks the step as done> <command...>
step() {
  local name="$1" done_marker="$2"
  shift 2
  if [ -e "$done_marker" ]; then
    echo "== $name: $done_marker exists, skipped"
  else
    echo "== $name: started $(date '+%F %T')"
    "$@"
    echo "== $name: finished $(date '+%F %T')"
  fi
}

# 1. Fixed train/dev split
python scripts/make_split.py --data_dir "$DATA_DIR"
# 2. Tuned BM25
python scripts/run_bm25.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID"
# 3. Zero-shot Contriever and its BM25 hybrid; the hybrid candidates supply the training negatives below
python scripts/run_dense.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID"

# 4. Bi-encoder fine-tuning on all 20k train instances
step "bi-encoder training" "outputs/ft_dense/ft_dense_all/epoch${DENSE_EPOCH}" \
  python scripts/train_dense.py --data_dir "$DATA_DIR" --config configs/ft_dense.json --train_on all --resume

# 5. Candidates from the fine-tuned bi-encoder and its BM25 hybrid
step "fine-tuned candidates" "outputs/hybrid_ftall/metrics.json" \
  python scripts/run_dense.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID" \
    --model "outputs/ft_dense/ft_dense_all/epoch${DENSE_EPOCH}" --name ftall --hybrid_weight "$HYBRID_WEIGHT"

# 6. DeBERTa-v3-base cross-encoder reranker on all 20k train instances
step "reranker training" "outputs/rerank/rerank_deberta_all/epoch${RERANK_EPOCH}" \
  python scripts/train_rerank.py --data_dir "$DATA_DIR" --config configs/rerank_deberta.json --train_on all --resume

# 7. Rerank the test candidates and write the Kaggle CSV
python scripts/rerank.py --data_dir "$DATA_DIR" --config configs/rerank_deberta.json \
  --ckpt "outputs/rerank/rerank_deberta_all/epoch${RERANK_EPOCH}" \
  --candidates outputs/hybrid_ftall/candidates_test.npz --split test \
  --rerank_k "$RERANK_K" --weight "$RERANK_WEIGHT" --out_dir outputs/rerank_final --student_id "$STUDENT_ID"

echo "Final submission: outputs/rerank_final/${STUDENT_ID}_final.csv"
