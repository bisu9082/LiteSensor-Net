#!/usr/bin/env bash
# Reproduce Table 3 — six-metric benchmark across 5 architectures × 5 seeds × 100 epochs.
# Runtime: ~45 min on a 2-core CPU sandbox, ~10 min on RTX 3090.
#
# Usage:
#     bash scripts/reproduce_table3.sh
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -f "data/raw/gas_drift/Dataset/batch1.dat" ]; then
  echo "ERROR: Dataset missing. Run: bash scripts/download_data.sh"
  exit 1
fi

mkdir -p results

echo "=== Table 3 reproduction starting ==="
echo "=== Deep models (4) ==="
for MODEL in litesensor inceptiontime1d resnet1d mobilenet1d; do
  echo ""
  echo "  Model: $MODEL — 5 seeds × 100 epochs"
  python run_table3_correction.py --model "$MODEL"
done

echo ""
echo "=== Classical baselines (SVM RBF + Random Forest) ==="
python - <<'PY'
import sys, csv, numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, '.')
from modules import data_loader as DL
b1 = DL.load_batch("data/raw/gas_drift/Dataset/batch1.dat", 1)
top = DL.select_top_features(b1.X, b1.y, k=64, seed=42)
X = b1.X[:, top]; y = b1.y
rows = []
for sd in [17, 42, 113, 271, 314]:
    np.random.seed(sd)
    idx = np.random.permutation(len(y)); n_test = int(0.30*len(y))
    Xte, yte = X[idx[:n_test]], y[idx[:n_test]]
    Xtr, ytr = X[idx[n_test:]], y[idx[n_test:]]
    sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    svm = SVC(kernel="rbf", C=10, gamma="scale", random_state=sd).fit(Xtr_s, ytr)
    rf  = RandomForestClassifier(n_estimators=100, random_state=sd).fit(Xtr_s, ytr)
    rows.append({"model": "svm_rbf",       "seed": sd, "acc": float(svm.score(Xte_s, yte))})
    rows.append({"model": "random_forest", "seed": sd, "acc": float(rf.score(Xte_s, yte))})
with open("results/raw_table3_classical.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["model","seed","acc"]); w.writeheader(); w.writerows(rows)
print("  SVM and RF written to results/raw_table3_classical.csv")
PY

echo ""
echo "=== Done ==="
echo "Outputs:"
echo "  results/raw_table3_correction.csv"
echo "  results/raw_table3_classical.csv"
