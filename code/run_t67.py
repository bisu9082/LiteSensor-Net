"""T6+T7: per-class metrics + confusion matrix + ECE + split-conformal coverage.

Trains LiteSensor on Batch 1 (paper setup, 5 seeds × 100 epochs) and saves:
    results/t6_t7_calibration/per_class_metrics.csv
    results/t6_t7_calibration/confusion_matrix_seed{X}.csv
    results/t6_t7_calibration/calibration.csv     (ECE, conformal coverage @ α=0.05)

Usage:
    python run_t67.py --seeds 17
    python run_t67.py --seeds 17,42,113,271,314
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
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

OUT = ROOT / "results" / "t6_t7_calibration"
OUT.mkdir(parents=True, exist_ok=True)


def cosine_warmup(ep, total=100, warmup=10, lr_max=3e-3):
    if ep < warmup: return lr_max * (ep+1) / warmup
    t = (ep - warmup) / (total - warmup)
    return lr_max * 0.5 * (1 + math.cos(math.pi * t))


def train_litesensor(Xt, yt, Xv, yv, epochs=100, bs=16, lr_max=3e-3):
    model = M.LiteSensorNet(in_ch=1, n_classes=6, widths=(32,64,64), dropout=0.30, kernel=3, return_features=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=5e-4)
    n = Xt.size(0); best_v = 0.0; best = None
    for ep in range(epochs):
        for g in opt.param_groups: g["lr"] = cosine_warmup(ep, epochs, 10, lr_max)
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            sel = perm[i:i+bs]
            out = model(Xt[sel])
            if isinstance(out, tuple): out = out[0]
            loss = F.cross_entropy(out, yt[sel], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            o = model(Xv)
            if isinstance(o, tuple): o = o[0]
            va = float((o.argmax(-1) == yv).float().mean())
        if va > best_v:
            best_v = va; best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    return model, best_v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="17,42,113,271,314")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    b1 = DL.load_batch(str(ROOT / ".." / "raw" / "gas_drift" / "Dataset" / "batch1.dat"), 1)
    top = DL.select_top_features(b1.X, b1.y, k=64, seed=42)
    X64 = b1.X[:, top]

    pc_path = OUT / "per_class_metrics.csv"
    cal_path = OUT / "calibration.csv"
    pc_fh = pc_path.open("a", newline=""); pcw = csv.writer(pc_fh)
    if pc_path.stat().st_size == 0:
        pcw.writerow(["seed","class","precision","recall","f1","support"])
    cal_fh = cal_path.open("a", newline=""); calw = csv.writer(cal_fh)
    if cal_path.stat().st_size == 0:
        calw.writerow(["seed","test_acc","macro_f1","ece_15bins","conformal_coverage_95","mean_setsize_95"])

    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        idx = np.random.permutation(len(b1.y))
        n_test = int(0.30 * len(b1.y))
        Xte, yte = X64[idx[:n_test]], b1.y[idx[:n_test]]
        Xtr, ytr = X64[idx[n_test:]], b1.y[idx[n_test:]]
        # carve a calibration set out of train (20%) for conformal
        perm = np.random.permutation(len(ytr))
        ncal = int(0.20 * len(ytr))
        cal_i, trn_i = perm[:ncal], perm[ncal:]
        Xcal, ycal = Xtr[cal_i], ytr[cal_i]
        Xtrn, ytrn = Xtr[trn_i], ytr[trn_i]
        mu = Xtrn.mean(0); sigma = Xtrn.std(0) + 1e-8
        Xtrn_s = (Xtrn - mu) / sigma; Xcal_s = (Xcal - mu) / sigma; Xte_s = (Xte - mu) / sigma
        # 80:20 val from trn
        p2 = np.random.permutation(len(ytrn)); v = int(0.20*len(p2))
        Xv = torch.as_tensor(Xtrn_s[p2[:v], None, :].astype(np.float32))
        yv = torch.as_tensor(ytrn[p2[:v]] - 1, dtype=torch.long)
        Xt = torch.as_tensor(Xtrn_s[p2[v:], None, :].astype(np.float32))
        yt = torch.as_tensor(ytrn[p2[v:]] - 1, dtype=torch.long)
        Xte_t = torch.as_tensor(Xte_s[:, None, :].astype(np.float32))
        Xcal_t = torch.as_tensor(Xcal_s[:, None, :].astype(np.float32))
        yte_z = yte - 1; ycal_z = ycal - 1

        t0 = time.time()
        model, best_v = train_litesensor(Xt, yt, Xv, yv, epochs=100, bs=16)
        model.eval()
        with torch.no_grad():
            out_te = model(Xte_t)
            if isinstance(out_te, tuple): out_te = out_te[0]
            probs_te = F.softmax(out_te, dim=-1).numpy()
            yhat = probs_te.argmax(axis=1)
            out_cal = model(Xcal_t)
            if isinstance(out_cal, tuple): out_cal = out_cal[0]
            probs_cal = F.softmax(out_cal, dim=-1).numpy()
        dt = time.time() - t0

        # per-class metrics
        p, r, f, s = precision_recall_fscore_support(yte_z, yhat, labels=list(range(6)), zero_division=0)
        for c in range(6):
            pcw.writerow([seed, c, round(p[c],4), round(r[c],4), round(f[c],4), int(s[c])])
        # confusion matrix
        cm = confusion_matrix(yte_z, yhat, labels=list(range(6)))
        np.savetxt(OUT / f"confusion_seed{seed}.csv", cm, fmt="%d", delimiter=",",
                   header="CWA-I,CWA-V,CWA-N,CWA-L,CWA-I_2,CWA-B")
        # ECE
        ece = EV.expected_calibration_error(probs_te, yte_z, n_bins=15)
        # Split-conformal at α=0.05
        # nonconformity score = 1 - softmax probability of true class on calibration set
        scores = 1.0 - probs_cal[np.arange(len(ycal_z)), ycal_z]
        alpha = 0.05
        n = len(scores)
        q_level = math.ceil((n+1)*(1-alpha))/n
        q_level = min(q_level, 1.0)
        q_hat = float(np.quantile(scores, q_level, method="higher"))
        # construct sets on test
        in_set = (1.0 - probs_te) <= q_hat   # (n_test, 6) bool
        covered = in_set[np.arange(len(yte_z)), yte_z].mean()
        mean_setsize = in_set.sum(axis=1).mean()
        acc = float((yhat == yte_z).mean())
        f1m = float(np.mean(f))
        calw.writerow([seed, round(acc,4), round(f1m,4), round(ece,4),
                       round(float(covered),4), round(float(mean_setsize),3)])
        print(f"  seed={seed}  acc={acc:.4f}  ECE={ece:.4f}  conformal_cov={covered:.3f}  setsize={mean_setsize:.2f}  t={dt:.1f}s")
    pc_fh.flush(); cal_fh.flush(); pc_fh.close(); cal_fh.close()
    print(f"\nFiles in {OUT}:")
    for p in OUT.iterdir():
        print(f"  {p.name}  ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
