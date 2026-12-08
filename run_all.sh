#!/usr/bin/env bash
# Reproduce the final pipeline. Usage: bash run_all.sh [studentID] [data_dir]
# Without an argument, the ID is read from the git-ignored file .student_id, else "studentID" is used.
#
# Steps 1-3 run on CPU or GPU. Steps 4-7 train and apply neural models and need a CUDA GPU
# (on one RTX 6000 Ada: roughly 33 hours from scratch, or ~13 hours if trained checkpoints are
# downloaded from Google Drive into outputs/ first; see README). Each step whose final output
# already exists is skipped, and interrupted training resumes from its last saved state.
# For the DeBERTa-v3-base + cross-fitted ensemble ablations, run bash run_ablations.sh afterwards.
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

if [ -e "outputs/test_rerank_deberta_large/scores_test.npz" ]; then
  echo "== cached test reranker scores exist, skipping steps 1-7"
else
  # 1. Fixed train/dev split
  python scripts/make_split.py --data_dir "$DATA_DIR"

  # 2. Tuned BM25
  step "BM25 retrieval" "outputs/bm25/metrics.json" \
    python scripts/run_bm25.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID"

  # 3. Zero-shot Contriever and its BM25 hybrid; the hybrid candidates supply the training negatives below
  step "zero-shot dense and hybrid" "outputs/hybrid/metrics.json" \
    python scripts/run_dense.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID"

  # 4. Bi-encoder fine-tuning on all 20k train instances
  step "bi-encoder training" "outputs/ft_dense/ft_dense_all/epoch${DENSE_EPOCH}" \
    python scripts/train_dense.py --data_dir "$DATA_DIR" --config configs/ft_dense.json --train_on all --resume

  # 5. Candidates from the fine-tuned bi-encoder and its BM25 hybrid
  step "fine-tuned candidates" "outputs/hybrid_ftall/metrics.json" \
    python scripts/run_dense.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID" \
      --model "outputs/ft_dense/ft_dense_all/epoch${DENSE_EPOCH}" --name ftall --hybrid_weight "$HYBRID_WEIGHT"

  # 6. DeBERTa-v3-large reranker on all 20k train instances (negatives from the zero-shot hybrid, lr 1e-5)
  step "large reranker training" "outputs/rerank/rerank_deberta_large_all/epoch${RERANK_EPOCH}" \
    python scripts/train_rerank.py --data_dir "$DATA_DIR" --config configs/rerank_deberta_large.json --train_on all --resume

  # 7. Test scores of the large reranker for the top RERANK_K candidates, in resumable blocks of 1,000 queries
  step "large reranker test scores" "outputs/test_rerank_deberta_large/scores_test.npz" \
    python scripts/rerank.py --data_dir "$DATA_DIR" --config configs/rerank_deberta_large.json \
      --ckpt "outputs/rerank/rerank_deberta_large_all/epoch${RERANK_EPOCH}" \
      --candidates outputs/hybrid_ftall/candidates_test.npz --split test --rerank_k "$RERANK_K" --weight "$RERANK_WEIGHT" \
      --chunk_size 1000 --out_dir outputs/test_rerank_deberta_large --student_id "$STUDENT_ID"
fi

# 8. Large reranker + review-date model + review-metadata model (CPU): second final Kaggle CSV
python scripts/date_rerank.py --data_dir "$DATA_DIR" --scores outputs/test_rerank_deberta_large/scores_test.npz \
  --weight "$RERANK_WEIGHT" --date_weight 0.5 --meta_weight 0.4 --out_dir outputs/large_final --student_id "$STUDENT_ID"

# 9. + dual softmax over all test queries (src/dual.py, temperature 1; CPU): the final Kaggle CSV
python scripts/date_rerank.py --data_dir "$DATA_DIR" --scores outputs/test_rerank_deberta_large/scores_test.npz \
  --weight "$RERANK_WEIGHT" --date_weight 0.5 --meta_weight 0.4 --dual_temperature 1 --out_dir outputs/dual_final \
  --student_id "$STUDENT_ID"

echo "Final submissions: outputs/dual_final/${STUDENT_ID}_final.csv (with dual softmax) and outputs/large_final/${STUDENT_ID}_final.csv (without)"
