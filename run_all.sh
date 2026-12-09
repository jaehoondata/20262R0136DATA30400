#!/usr/bin/env bash
# Reproduce the final submissions. Usage: bash run_all.sh [fast|checkpoint|full] [name] [data_dir]
#
#   fast        (default, CPU, < 1 min)  Steps 8-9 from the cached test reranker scores on Google Drive.
#   checkpoint  (CUDA GPU, ~13 h)        Steps 1-3, 5, 7-9: recompute the test reranker scores from the trained
#                                        bi-encoder and DeBERTa-v3-large checkpoints on Google Drive.
#   full        (CUDA GPU, ~33 h)        Steps 1-9: train both models from scratch, then score and post-process.
#
# Put the whole Google Drive folder into outputs/ (see README); each mode uses only the files it needs and writes
# its results to its own folder, so downloaded files never short-circuit a heavier mode:
#   fast -> outputs/{large_final,dual_final}/   checkpoint -> outputs/checkpoint/...   full -> outputs/full/...
# The optional name sets the CSV file name <name>_final.csv (default: the git-ignored file .student_id if present,
# else "studentID"); it does not change any result.
# Each step whose final output already exists is skipped, and interrupted training resumes from its last saved state.
# For the DeBERTa-v3-base + cross-fitted ensemble ablations, run bash run_ablations.sh afterwards.
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-fast}"
STUDENT_ID="${2:-$(cat .student_id 2>/dev/null || echo studentID)}"
DATA_DIR="${3:-data}"
case "$MODE" in
  fast|checkpoint|full) ;;
  *) echo "Usage: bash run_all.sh [fast|checkpoint|full] [name] [data_dir]  (got mode '$MODE')" >&2; exit 1 ;;
esac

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

require() {
  for f in "$@"; do
    if [ ! -e "$f" ]; then
      echo "$MODE mode needs $f: download it from the Google Drive folder linked in README.md into outputs/" >&2
      exit 1
    fi
  done
}

case "$MODE" in
  fast)
    SCORES=outputs/test_rerank_deberta_large/scores_test.npz
    OUT=outputs
    require "$SCORES" ;;
  checkpoint)
    DENSE_CKPT="outputs/ft_dense/ft_dense_all/epoch${DENSE_EPOCH}"
    RERANK_CKPT="outputs/rerank/rerank_deberta_large_all/epoch${RERANK_EPOCH}"
    HYBRID_NAME=ftall
    OUT=outputs/checkpoint
    require "$DENSE_CKPT/model.safetensors" "$RERANK_CKPT/model.safetensors" ;;
  full)
    DENSE_CKPT="outputs/full/ft_dense_all/epoch${DENSE_EPOCH}"
    RERANK_CKPT="outputs/full/rerank_deberta_large_all/epoch${RERANK_EPOCH}"
    HYBRID_NAME=ftall_full
    OUT=outputs/full ;;
esac

if [ "$MODE" != fast ]; then
  SCORES="$OUT/test_rerank_deberta_large/scores_test.npz"

  # 1. Fixed train/dev split
  python scripts/make_split.py --data_dir "$DATA_DIR"

  # 2. Tuned BM25
  step "BM25 retrieval" "outputs/bm25/metrics.json" \
    python scripts/run_bm25.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID"

  # 3. Zero-shot Contriever and its BM25 hybrid; the hybrid candidates supply the training negatives below
  step "zero-shot dense and hybrid" "outputs/hybrid/metrics.json" \
    python scripts/run_dense.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID"

  # 4. Bi-encoder fine-tuning on all 20k train instances (full mode only)
  if [ "$MODE" = full ]; then
    step "bi-encoder training" "$DENSE_CKPT" \
      python scripts/train_dense.py --data_dir "$DATA_DIR" --config configs/ft_dense.json --train_on all --resume \
        --out_dir outputs/full/ft_dense_all
  fi

  # 5. Candidates from the fine-tuned bi-encoder and its BM25 hybrid
  step "fine-tuned candidates" "outputs/hybrid_${HYBRID_NAME}/metrics.json" \
    python scripts/run_dense.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID" \
      --model "$DENSE_CKPT" --name "$HYBRID_NAME" --hybrid_weight "$HYBRID_WEIGHT"

  # 6. DeBERTa-v3-large reranker on all 20k train instances (negatives from the zero-shot hybrid, lr 1e-5; full mode only)
  if [ "$MODE" = full ]; then
    step "large reranker training" "$RERANK_CKPT" \
      python scripts/train_rerank.py --data_dir "$DATA_DIR" --config configs/rerank_deberta_large.json --train_on all \
        --resume --out_dir outputs/full/rerank_deberta_large_all
  fi

  # 7. Test scores of the large reranker for the top RERANK_K candidates, in resumable blocks of 1,000 queries
  step "large reranker test scores" "$SCORES" \
    python scripts/rerank.py --data_dir "$DATA_DIR" --config configs/rerank_deberta_large.json --ckpt "$RERANK_CKPT" \
      --candidates "outputs/hybrid_${HYBRID_NAME}/candidates_test.npz" --split test --rerank_k "$RERANK_K" \
      --weight "$RERANK_WEIGHT" --chunk_size 1000 --out_dir "$OUT/test_rerank_deberta_large" --student_id "$STUDENT_ID"
fi

# 8. Large reranker + review-date model + review-metadata model (CPU): second final Kaggle CSV
python scripts/date_rerank.py --data_dir "$DATA_DIR" --scores "$SCORES" \
  --weight "$RERANK_WEIGHT" --date_weight 0.5 --meta_weight 0.4 --out_dir "$OUT/large_final" --student_id "$STUDENT_ID"

# 9. + dual softmax over all test queries (src/dual.py, temperature 1; CPU): the final Kaggle CSV
python scripts/date_rerank.py --data_dir "$DATA_DIR" --scores "$SCORES" \
  --weight "$RERANK_WEIGHT" --date_weight 0.5 --meta_weight 0.4 --dual_temperature 1 --out_dir "$OUT/dual_final" \
  --student_id "$STUDENT_ID"

echo "Final submissions ($MODE mode): $OUT/dual_final/${STUDENT_ID}_final.csv (with dual softmax) and" \
  "$OUT/large_final/${STUDENT_ID}_final.csv (without)"
