"""Risk Mitigation #1: re-evaluate KD-DM under the originally submitted protocol
(random within-batch 70:30) to demonstrate that the 51 pp gap vs chronological
is a deterministic protocol effect, not a measurement error.

Output: results/risk_mitigation/protocol_comparison.csv
"""
import argparse, csv, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from modules import data_loader as DL
from modules import models as M
from modules import evaluate as EV
from modules import training as TR
from modules import kd_dm as KD


def reshape16x8(X):
    return DL.reshape_for_sensors(X, n_sensors=16, n_feat_per_sensor=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="17,42")
    ap.add_argument("--batches", default="2,3,4,5,6,7,8,9,10")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    target_batches = [int(b) for b in args.batches.split(",")]

    batches = DL.load_all_batches(str(ROOT / ".." / "raw" / "gas_drift" / "Dataset"),
                                    n_batches=10)
    out_csv = ROOT / "results" / "risk_mitigation" / "protocol_comparison.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fh = out_csv.open("a", newline="")
    w = csv.writer(fh)
    if out_csv.stat().st_size == 0:
        w.writerow(["seed", "target_batch", "protocol", "method", "acc", "f1", "n_test"])

    for seed in seeds:
        np.random.seed(seed); torch.manual_seed(seed)
        b1 = batches[0]
        n_test = int(0.30 * len(b1.y))
        Xtr_b1, ytr_b1 = b1.X[:len(b1.y)-n_test], b1.y[:len(b1.y)-n_test]
        mu, sigma = DL.fit_standardiser(Xtr_b1)
        Xtr_n = DL.standardise(Xtr_b1, mu, sigma)
        Xtr_in = reshape16x8(Xtr_n); ytr = ytr_b1 - 1
        idx = np.arange(len(ytr)); np.random.shuffle(idx); v = int(0.20*len(idx))
        teacher = M.LiteSensorNet(in_ch=16, n_classes=6, widths=(32,64,64),
                                    dropout=0.30, kernel=3, return_features=True)
        res = TR.train_supervised(teacher, Xtr_in[idx[v:]], ytr[idx[v:]],
                                  Xtr_in[idx[:v]], ytr[idx[:v]],
                                  epochs=30, lr=3e-3, batch_size=32, device="cpu")
        teacher.load_state_dict(res.best_state)

        for bid in target_batches:
            b_tgt = batches[bid-1]
            X_b = DL.standardise(b_tgt.X, mu, sigma)
            bd = DL.BatchData(bid, X_b, b_tgt.y, b_tgt.order)
            for protocol in ["random", "chronological"]:
                if protocol == "random":
                    il, iu, ite = DL.stratified_random_split(
                        bd, target_labeled_fraction=0.20, test_holdout_fraction=0.30,
                        rng=np.random.default_rng(seed),
                    )
                else:
                    il, iu, ite = DL.stratified_chronological_split(
                        bd, target_labeled_fraction=0.20, test_holdout_fraction=0.30,
                        rng=np.random.default_rng(seed),
                    )
                if len(il) == 0: continue
                Xl = reshape16x8(X_b[il]); yl = torch.as_tensor(b_tgt.y[il]-1, dtype=torch.long)
                Xu = reshape16x8(X_b[iu]) if len(iu) else np.zeros((0,16,8), dtype=np.float32)
                Xte = reshape16x8(X_b[ite]); yte = b_tgt.y[ite] - 1
                student = M.LiteSensorNet(in_ch=16, n_classes=6, widths=(32,64,64),
                                            dropout=0.30, kernel=3, return_features=True)
                student.load_state_dict(teacher.state_dict())
                student, _ = KD.fine_tune_kd_dm(
                    teacher, student,
                    torch.as_tensor(Xl, dtype=torch.float32),
                    yl,
                    torch.as_tensor(Xu, dtype=torch.float32),
                    epochs=25, alpha=0.7, T=2.0, lr=2e-3,
                    batch_size=256, device="cpu",
                )
                yhat = TR.predict(student, Xte, device="cpu")
                acc = EV.accuracy(yte, yhat); f1 = EV.macro_f1(yte, yhat)
                w.writerow([seed, bid, protocol, "KD-DM-20",
                            round(acc,4), round(f1,4), len(yte)])
                fh.flush()
                print(f"  seed={seed}  B{bid}  {protocol:14}  KD-DM-20 acc={acc:.4f}  f1={f1:.4f}")
    fh.close()


if __name__ == "__main__":
    main()
