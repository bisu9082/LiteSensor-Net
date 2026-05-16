#!/usr/bin/env bash
# Reproduce all paper experiments end-to-end. CPU runtime ~6-8 h, GPU ~1.5 h.
#
# Phases:
#   1. Table 3 benchmark (Phase 2)
#   2. KD-DM Task A drift compensation (Phase 3 — 21 chunks via analysis_main.py)
#   3. Random vs chronological protocol sensitivity (RM-1)
#   4. Wörner cross-platform validation (T8)
#   5. PTQ vs QAT under drift (T3)
#   6. LOO compression ablation (T4)
#   7. Per-class + ECE + conformal (T6+T7)
#   8. KD-DM v4 grid (T2)
#
# Usage:
#     bash scripts/reproduce_all_paper.sh
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -f "data/raw/gas_drift/Dataset/batch1.dat" ]; then
  echo "ERROR: Dataset missing. Run: bash scripts/download_data.sh"; exit 1
fi

echo "==> Phase 1: Table 3"
bash scripts/reproduce_table3.sh

echo ""
echo "==> Phase 2: Task A drift compensation (resumable chunks)"
# Loop until all 21 chunks complete
for i in $(seq 1 25); do
  python analysis_main.py --resume --device cpu || break
  REMAINING=$(python -c "import json,sys; \
    d=json.load(open('results/progress.json')); \
    print(21 - len(d['done']))" 2>/dev/null || echo 21)
  if [ "$REMAINING" = "0" ]; then break; fi
done

echo ""
echo "==> Phase 3: Protocol sensitivity (RM-1)"
python run_random_split_kdm.py --seeds 17,42 --batches 2,3,4,5,6,7,8,9,10

echo ""
echo "==> Phase 4: Wörner cross-platform (T8)"
python run_t8_worner.py --seeds 17,42,113

echo ""
echo "==> Phase 5: PTQ vs QAT under drift (T3)"
python run_t3_qat.py --seeds 17,42 --batches 8,9,10

echo ""
echo "==> Phase 6: LOO compression ablation (T4)"
python run_t4_loo.py

echo ""
echo "==> Phase 7: per-class + ECE + conformal (T6+T7)"
python run_t67.py

echo ""
echo "==> Phase 8: KD-DM v4 grid (T2)"
python run_kdm_v4.py --mode grid --seeds 17,42

echo ""
echo "==> ALL EXPERIMENTS COMPLETE."
echo "Aggregated raw outputs in: results/"
