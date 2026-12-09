#!/usr/bin/env bash
# Reproduce the DeBERTa-v3-base + cross-fitted ensemble ablations (not needed for the final large submissions).
# Usage: bash run_ablations.sh [name] [data_dir]   (name only sets the CSV file name; default as in run_all.sh)
# Requires the BM25, zero-shot hybrid, and fine-tuned hybrid candidates written by bash run_all.sh checkpoint.
set -euo pipefail
cd "$(dirname "$0")"

STUDENT_ID="${1:-$(cat .student_id 2>/dev/null || echo studentID)}"
DATA_DIR="${2:-data}"

DENSE_EPOCH=3
HYBRID_WEIGHT=2.0
RERANK_EPOCH=2
RERANK_K=100
RERANK_WEIGHT=0.25

for req in outputs/bm25/candidates_train.npz outputs/hybrid/candidates_train.npz outputs/hybrid_ftall/candidates_test.npz; do
  if [ ! -e "$req" ]; then
    echo "Missing prerequisite: $req (run bash run_all.sh checkpoint first)" >&2
    exit 1
  fi
done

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

# A1. DeBERTa-v3-base cross-encoder reranker on all 20k train instances (negatives from the zero-shot hybrid)
step "base reranker training" "outputs/rerank/rerank_deberta_all/epoch${RERANK_EPOCH}" \
  python scripts/train_rerank.py --data_dir "$DATA_DIR" --config configs/rerank_deberta.json --train_on all --resume

# A2. Cross-fitted candidates on all 20k train instances: two bi-encoders, each trained on one half (the "train" part
#     of its fold file, hence --train_on train16k) and used for the other half
python scripts/crossfit.py split --base all --data_dir "$DATA_DIR"
for f in 0 1; do
  step "cross-fit bi-encoder, fold $f" "outputs/ft_dense/cf_all_f$f/epoch${DENSE_EPOCH}" \
    python scripts/train_dense.py --data_dir "$DATA_DIR" --config configs/ft_dense.json --split "splits/cf_all_f$f.json" \
      --train_on train16k --out_dir "outputs/ft_dense/cf_all_f$f" --resume
  step "cross-fit candidates, fold $f" "outputs/hybrid_cf_all_f$f/metrics.json" \
    python scripts/run_dense.py --data_dir "$DATA_DIR" --split "splits/cf_all_f$f.json" --student_id "$STUDENT_ID" \
      --model "outputs/ft_dense/cf_all_f$f/epoch${DENSE_EPOCH}" --name "cf_all_f$f" --hybrid_weight "$HYBRID_WEIGHT"
done
step "cross-fit merge" "outputs/hybrid_cf_all/metrics.json" \
  python scripts/crossfit.py merge --base all --data_dir "$DATA_DIR"

# A3. Second DeBERTa-v3-base reranker on all 20k, negatives from the cross-fitted candidates
step "cross-fit reranker training" "outputs/rerank/rerank_deberta_cf_all/epoch${RERANK_EPOCH}" \
  python scripts/train_rerank.py --data_dir "$DATA_DIR" --config configs/rerank_deberta_cf.json --train_on all --resume

# A4. Test scores of both base rerankers for the top RERANK_K candidates (each also writes a single-model CSV)
for m in rerank_deberta rerank_deberta_cf; do
  step "test scores ($m)" "outputs/test_${m}/scores_test.npz" \
    python scripts/rerank.py --data_dir "$DATA_DIR" --config "configs/$m.json" \
      --ckpt "outputs/rerank/${m}_all/epoch${RERANK_EPOCH}" \
      --candidates outputs/hybrid_ftall/candidates_test.npz --split test \
      --rerank_k "$RERANK_K" --weight "$RERANK_WEIGHT" --out_dir "outputs/test_${m}" --student_id "$STUDENT_ID"
done

# A5. Equal-weight ensemble of the two base rerankers (text only; ablation without dates)
python scripts/ensemble.py --data_dir "$DATA_DIR" --scores outputs/test_rerank_deberta/scores_test.npz \
  outputs/test_rerank_deberta_cf/scores_test.npz --weight "$RERANK_WEIGHT" --out_dir outputs/ensemble_final \
  --student_id "$STUDENT_ID"

# A6. + review-date model (ablation without metadata)
python scripts/date_rerank.py --data_dir "$DATA_DIR" --scores outputs/test_rerank_deberta/scores_test.npz \
  outputs/test_rerank_deberta_cf/scores_test.npz --weight "$RERANK_WEIGHT" --date_weight 0.5 --meta_weight 0 \
  --out_dir outputs/date_final --student_id "$STUDENT_ID"

# A7. + review-metadata model (ablation: final pipeline with the two base rerankers instead of large)
python scripts/date_rerank.py --data_dir "$DATA_DIR" --scores outputs/test_rerank_deberta/scores_test.npz \
  outputs/test_rerank_deberta_cf/scores_test.npz --weight "$RERANK_WEIGHT" --date_weight 0.5 --meta_weight 0.4 \
  --out_dir outputs/meta_final --student_id "$STUDENT_ID"

echo "Ablation CSVs: outputs/{ensemble_final,date_final,meta_final}/${STUDENT_ID}_final.csv"
