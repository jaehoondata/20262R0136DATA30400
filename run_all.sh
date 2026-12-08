#!/usr/bin/env bash
# Reproduce the full pipeline. Usage: bash run_all.sh [studentID] [data_dir]
# Without an argument, the ID is read from the git-ignored file .student_id, else "studentID" is used.
#
# Steps 1-3 run on CPU or GPU. Steps 4-10 and 13-14 train and apply neural models and need a CUDA GPU
# (on one RTX 6000 Ada: steps 4-10 roughly 30 hours, the DeBERTa-v3-large reranker of steps 13-14 roughly
# 19 + 13 hours; see README). Each training step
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

# 6. DeBERTa-v3-base cross-encoder reranker on all 20k train instances (negatives from the zero-shot hybrid)
step "reranker training" "outputs/rerank/rerank_deberta_all/epoch${RERANK_EPOCH}" \
  python scripts/train_rerank.py --data_dir "$DATA_DIR" --config configs/rerank_deberta.json --train_on all --resume

# 7. Cross-fitted candidates on all 20k train instances: two bi-encoders, each trained on one half (the "train" part
#    of its fold file, hence --train_on train16k) and used for the other half
python scripts/crossfit.py split --base all --data_dir "$DATA_DIR"
for f in 0 1; do
  step "cross-fit bi-encoder, fold $f" "outputs/ft_dense/cf_all_f$f/epoch${DENSE_EPOCH}" \
    python scripts/train_dense.py --data_dir "$DATA_DIR" --config configs/ft_dense.json --split "splits/cf_all_f$f.json" \
      --train_on train16k --out_dir "outputs/ft_dense/cf_all_f$f" --resume
  step "cross-fit candidates, fold $f" "outputs/hybrid_cf_all_f$f/metrics.json" \
    python scripts/run_dense.py --data_dir "$DATA_DIR" --split "splits/cf_all_f$f.json" \
      --model "outputs/ft_dense/cf_all_f$f/epoch${DENSE_EPOCH}" --name "cf_all_f$f" --hybrid_weight "$HYBRID_WEIGHT"
done
step "cross-fit merge" "outputs/hybrid_cf_all/metrics.json" python scripts/crossfit.py merge --base all --data_dir "$DATA_DIR"

# 8. Second DeBERTa-v3-base reranker on all 20k, negatives from the cross-fitted candidates
step "cross-fit reranker training" "outputs/rerank/rerank_deberta_cf_all/epoch${RERANK_EPOCH}" \
  python scripts/train_rerank.py --data_dir "$DATA_DIR" --config configs/rerank_deberta_cf.json --train_on all --resume

# 9. Test scores of both rerankers for the top RERANK_K candidates (each also writes a single-model CSV)
for m in rerank_deberta rerank_deberta_cf; do
  python scripts/rerank.py --data_dir "$DATA_DIR" --config "configs/$m.json" \
    --ckpt "outputs/rerank/${m}_all/epoch${RERANK_EPOCH}" \
    --candidates outputs/hybrid_ftall/candidates_test.npz --split test \
    --rerank_k "$RERANK_K" --weight "$RERANK_WEIGHT" --out_dir "outputs/test_${m}" --student_id "$STUDENT_ID"
done

# 10. Equal-weight ensemble of the two rerankers (text only; kept as the ablation without the date model)
python scripts/ensemble.py --data_dir "$DATA_DIR" --scores outputs/test_rerank_deberta/scores_test.npz \
  outputs/test_rerank_deberta_cf/scores_test.npz --weight "$RERANK_WEIGHT" --out_dir outputs/ensemble_final \
  --student_id "$STUDENT_ID"

# 11. Review-date model (src/dates.py, CPU, about a minute) added to the same ensemble scores (ablation without metadata)
python scripts/date_rerank.py --data_dir "$DATA_DIR" --scores outputs/test_rerank_deberta/scores_test.npz \
  outputs/test_rerank_deberta_cf/scores_test.npz --weight "$RERANK_WEIGHT" --date_weight 0.5 --meta_weight 0 \
  --out_dir outputs/date_final --student_id "$STUDENT_ID"

# 12. + review-metadata model (src/meta.py: rating, helpful votes, verified purchase; CPU) on the two base rerankers
#     (ablation: the final pipeline with DeBERTa-v3-base instead of large)
python scripts/date_rerank.py --data_dir "$DATA_DIR" --scores outputs/test_rerank_deberta/scores_test.npz \
  outputs/test_rerank_deberta_cf/scores_test.npz --weight "$RERANK_WEIGHT" --date_weight 0.5 --meta_weight 0.4 \
  --out_dir outputs/meta_final --student_id "$STUDENT_ID"

# 13. DeBERTa-v3-large reranker on all 20k train instances (same data and negatives as step 6, lr 1e-5)
step "large reranker training" "outputs/rerank/rerank_deberta_large_all/epoch${RERANK_EPOCH}" \
  python scripts/train_rerank.py --data_dir "$DATA_DIR" --config configs/rerank_deberta_large.json --train_on all --resume

# 14. Test scores of the large reranker for the top RERANK_K candidates, in resumable blocks of 1,000 queries
step "large reranker test scores" "outputs/test_rerank_deberta_large/scores_test.npz" \
  python scripts/rerank.py --data_dir "$DATA_DIR" --config configs/rerank_deberta_large.json \
    --ckpt "outputs/rerank/rerank_deberta_large_all/epoch${RERANK_EPOCH}" \
    --candidates outputs/hybrid_ftall/candidates_test.npz --split test --rerank_k "$RERANK_K" --weight "$RERANK_WEIGHT" \
    --chunk_size 1000 --out_dir outputs/test_rerank_deberta_large --student_id "$STUDENT_ID"

# 15. The large reranker alone + review-date model + review-metadata model (CPU): second final Kaggle CSV
python scripts/date_rerank.py --data_dir "$DATA_DIR" --scores outputs/test_rerank_deberta_large/scores_test.npz \
  --weight "$RERANK_WEIGHT" --date_weight 0.5 --meta_weight 0.4 --out_dir outputs/large_final --student_id "$STUDENT_ID"

# 16. + dual softmax over all test queries (src/dual.py, temperature 1; CPU): the final Kaggle CSV
python scripts/date_rerank.py --data_dir "$DATA_DIR" --scores outputs/test_rerank_deberta_large/scores_test.npz \
  --weight "$RERANK_WEIGHT" --date_weight 0.5 --meta_weight 0.4 --dual_temperature 1 --out_dir outputs/dual_final \
  --student_id "$STUDENT_ID"

echo "Final submissions: outputs/dual_final/${STUDENT_ID}_final.csv (with dual softmax) and outputs/large_final/${STUDENT_ID}_final.csv (without)"
