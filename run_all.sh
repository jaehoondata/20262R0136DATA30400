#!/usr/bin/env bash
# Reproduce the full pipeline. Usage: bash run_all.sh [studentID] [data_dir]
# Without an argument, the ID is read from the git-ignored file .student_id, else "studentID" is used.
set -euo pipefail
cd "$(dirname "$0")"

STUDENT_ID="${1:-$(cat .student_id 2>/dev/null || echo studentID)}"
DATA_DIR="${2:-data}"

python scripts/make_split.py --data_dir "$DATA_DIR"
python scripts/run_bm25.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID"
python scripts/run_dense.py --data_dir "$DATA_DIR" --student_id "$STUDENT_ID"
