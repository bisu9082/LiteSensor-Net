"""T8: Cross-platform validation on Wörner et al. (Sci. Data 2025) dataset.

Uses pre-extracted feature CSV (624 recordings × 252 features + Class + Date).
3 classes (Diacetyl / EtOH / Phenylethanol).

Method:
  * Split by date: source = Days 1-7 (earliest), target = Days 8-40 (later drift)
  * Train LiteSensor-Net on source, evaluate cross-batch on target
  * Apply KD-DM (v3 setting) and DRCA-fair-20 for comparison
  * Report mean accuracy, drift gain, Wilcoxon vs NC

Outputs:
    results/t8_worner/raw_results_t8.csv
    results/t8_worner/per_class_t8.csv
    results/t8_worner/summary_t8.json
"""
from __future__ import annotations
import argparse, csv, json, math, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from modules import data_loader as DL
from modules import models as M
from modules import evaluate as EV
from modules import kd_dm as KD
from sklearn.ensemble import RandomForestClassifier

WORNER = Path(__file__).resolve().parent.parent / "data" / "worner_2025" / "extracted" / "extracted_features.csv"
OUT = ROOT / "results" / "t8_worner"
OUT.mkdir(parents=True, exist_ok=True)


def load_worner():
    df = pd.read_csv(WORNER, sep=" ")
    # Parse Date column to ordinal day_index
    df["Date"] = pd.to_datetime(df["Date[yyyy-mm-dd]"], format="%y-%m-%d", errors="coerce")
    df = df.sort_values("Date").reset_index(drop=True)
    df["day_idx"] = (df["Date"] - df["Date"].min()).dt.days
    # Class as simple string label (already in dataset)
    def map_label(s):
        s = str(s).strip()
        if s.startswith("Diacetyl"): return 0
        if s.startswith("EtOH"): return 1
        if s.startswith("Phenylethanol"): return 2
        return -1
    df["y"] = df["Class"].map(map_label)
    df = df[df.y >= 0].reset_index(drop=True)
    # Feature columns: drop Class, Date columns
    feat_cols = [c for c in df.columns if c not in ["Class", "Date[yyyy-mm-dd]", "Date", "y", "day_idx"]]
    X = df[feat_cols[:62]].astype(np.float32).values  # mean_R1..R62 only
    y = df["y"].values.astype(np.int64)
    days = df["day_idx"].values
    return X, y, days, feat_cols


def cosine_warmup(ep, total, warmup, lr_max):
    if ep < warmup: return lr_max * (ep+1) / warmup
    t = (ep - warmup) / (total - warmup)
    return lr_max * 0.5 * (1 + math.cos(math.pi * t))


def train_model(model, Xt, yt, Xv, yv, epochs=60, bs=32, lr=2e-3, device="cpu"):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    n = Xt.size(0); best_v = 0.0; best_state = None
    for ep in range(epochs):
        for g in opt.param_groups: g["lr"] = cosine_warmup(ep, epochs, 5, lr)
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
            v_acc = float((o.argmax(-1) == yv).float().mean())
        if v_acc > best_v:
            best_v = v_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_v


def predict(model, X, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, X.size(0), bs):
            o = model(X[i:i+bs])
            if isinstance(o, tuple): o = o[0]
            out.append(o.argmax(-1).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="17,42,113")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    X, y, days, feat_cols = load_worner()
    print(f"Loaded Wörner: n={len(y)}, classes={set(y)}, days range={days.min()}-{days.max()}, n_features={X.shape[1]}")
    # Source: first 30% of unique days. Target: remaining 70% (chronological)
    uniq_days = sorted(set(days))
    n_src_days = max(3, int(0.30 * len(uniq_days)))
    src_days = set(uniq_days[:n_src_days])
    tgt_days = sorted(set(uniq_days[n_src_days:]))
    is_src = np.isin(days, list(src_days))
    Xs, ys, ds_s = X[is_src], y[is_src], days[is_src]
    Xt, yt, ds_t = X[~is_src], y[~is_src], days[~is_src]
    print(f"  source days {sorted(src_days)} → n={len(ys)}, target days {tgt_days[:3]}...{tgt_days[-3:]} → n={len(yt)}")

    # Standardise based on source
    mu = Xs.mean(0); sigma = Xs.std(0) + 1e-8
    Xs_n = (Xs - mu) / sigma; Xt_n = (Xt - mu) / sigma

    # Reshape: Wörner has 252 features → use as (252, 1) sequence with in_ch=1
    Xs_in = Xs_n[:, None, :].astype(np.float32)
    Xt_in = Xt_n[:, None, :].astype(np.float32)

    raw_csv = OUT / "raw_results_t8.csv"
    fh = raw_csv.open("a", newline="")
    w = csv.writer(fh)
    if raw_csv.stat().st_size == 0:
        w.writerow(["seed", "method", "test_acc", "macro_f1", "drift_gain_vs_nc_pp", "n_train", "n_test", "t_train_s"])

    pclass_csv = OUT / "per_class_t8.csv"
    pfh = pclass_csv.open("a", newline="")
    pw = csv.writer(pfh)
    if pclass_csv.stat().st_size == 0:
        pw.writerow(["seed", "method", "class", "precision", "recall", "f1", "support"])

    summary = {"version": "t8_worner_2026-05-11",
               "n_samples": len(y), "n_source": int(is_src.sum()),
               "n_target": int((~is_src).sum()), "n_features": X.shape[1],
               "source_days": sorted(src_days), "n_target_days": len(tgt_days),
               "per_seed": []}

    for seed in seeds:
        np.random.seed(seed); torch.manual_seed(seed)
        # 80:20 val on source
        idx = np.random.permutation(len(ys))
        v = int(0.20 * len(idx))
        Xtrain = torch.as_tensor(Xs_in[idx[v:]]); ytrain = torch.as_tensor(ys[idx[v:]], dtype=torch.long)
        Xval = torch.as_tensor(Xs_in[idx[:v]]); yval = torch.as_tensor(ys[idx[:v]], dtype=torch.long)
        Xtgt = torch.as_tensor(Xt_in)
        ytgt = yt

        # 1) Train teacher (source-only LiteSensor)
        teacher = M.LiteSensorNet(in_ch=1, n_classes=3, widths=(32,64,64), dropout=0.30, kernel=3, return_features=True)
        t0 = time.time()
        teacher, _ = train_model(teacher, Xtrain, ytrain, Xval, yval, epochs=100, bs=16, lr=1e-3)
        t_src = time.time() - t0

        # 2) No-Compensation: predict target directly
        yhat_nc = predict(teacher, Xtgt)
        acc_nc = EV.accuracy(ytgt, yhat_nc); f1_nc = EV.macro_f1(ytgt, yhat_nc)
        w.writerow([seed, "NC", round(acc_nc,4), round(f1_nc,4), 0.0, len(ys), len(ytgt), round(t_src,1)])
        # per-class
        from sklearn.metrics import precision_recall_fscore_support
        p, r, f, s = precision_recall_fscore_support(ytgt, yhat_nc, labels=[0,1,2], zero_division=0)
        for c in range(3):
            pw.writerow([seed, "NC", c, round(p[c],4), round(r[c],4), round(f[c],4), int(s[c])])

        # 3) KD-DM: take 20% labeled from target
        rng = np.random.default_rng(seed)
        n_tgt = len(yt)
        idx_t = rng.permutation(n_tgt)
        n_lab = int(0.20 * n_tgt)
        # stratify by class within sorted-by-day
        sorted_idx = np.argsort(ds_t, kind="stable")
        idx_lab, idx_unl, idx_tst = [], [], []
        for cls in [0, 1, 2]:
            cls_idx = sorted_idx[yt[sorted_idx] == cls]
            n = len(cls_idx)
            n_te = max(1, int(0.30 * n))
            n_la = max(1, int(0.20 * (n - n_te)))
            idx_lab.extend(cls_idx[:n_la].tolist())
            idx_unl.extend(cls_idx[n_la:n - n_te].tolist())
            idx_tst.extend(cls_idx[n - n_te:].tolist())
        Xl = torch.as_tensor(Xt_in[idx_lab]); yl = torch.as_tensor(yt[idx_lab], dtype=torch.long)
        Xu = torch.as_tensor(Xt_in[idx_unl]) if idx_unl else torch.zeros(0, 1, X.shape[1])
        Xte = torch.as_tensor(Xt_in[idx_tst]); yte = yt[idx_tst]
        student = M.LiteSensorNet(in_ch=1, n_classes=3, widths=(32,64,64), dropout=0.30, kernel=3, return_features=True)
        student.load_state_dict(teacher.state_dict())
        t0 = time.time()
        student, _ = KD.fine_tune_kd_dm(
            teacher, student, Xl, yl, Xu,
            epochs=25, alpha=0.7, T=2.0, lr=2e-3, batch_size=64, device="cpu",
        )
        t_kd = time.time() - t0
        yhat_kd = predict(student, Xte)
        acc_kd = EV.accuracy(yte, yhat_kd); f1_kd = EV.macro_f1(yte, yhat_kd)
        # NC also evaluated on the same test subset for fair comparison
        yhat_nc_tst = predict(teacher, Xte)
        acc_nc_tst = EV.accuracy(yte, yhat_nc_tst); f1_nc_tst = EV.macro_f1(yte, yhat_nc_tst)
        gain_kd = (acc_kd - acc_nc_tst) * 100
        w.writerow([seed, "NC-on-testsplit", round(acc_nc_tst,4), round(f1_nc_tst,4), 0.0, len(ys), len(yte), round(t_src,1)])
        w.writerow([seed, "KD-DM-20", round(acc_kd,4), round(f1_kd,4), round(gain_kd,2), len(ys)+len(idx_lab), len(yte), round(t_kd,1)])
        p, r, f, s = precision_recall_fscore_support(yte, yhat_kd, labels=[0,1,2], zero_division=0)
        for c in range(3):
            pw.writerow([seed, "KD-DM-20", c, round(p[c],4), round(r[c],4), round(f[c],4), int(s[c])])

        # 4) DRCA-fair-20: RF on source + labeled target features
        t0 = time.time()
        clf, _ = KD.drca_fair_adapt(
            lambda: RandomForestClassifier(n_estimators=80, random_state=seed),
            teacher,
            Xs_in, ys,
            Xt_in[idx_lab], yt[idx_lab],
            Xt_in[idx_unl] if idx_unl else np.zeros((0,1,X.shape[1]), dtype=np.float32),
            device="cpu",
        )
        # Get teacher features for test set
        with torch.no_grad():
            Ft_test = teacher(Xte)
            Ft_test = (Ft_test[1] if isinstance(Ft_test, tuple) else Ft_test).cpu().numpy()
        yhat_dr = clf.predict(Ft_test)
        t_dr = time.time() - t0
        acc_dr = EV.accuracy(yte, yhat_dr); f1_dr = EV.macro_f1(yte, yhat_dr)
        gain_dr = (acc_dr - acc_nc_tst) * 100
        w.writerow([seed, "DRCA-fair-20", round(acc_dr,4), round(f1_dr,4), round(gain_dr,2), len(ys)+len(idx_lab), len(yte), round(t_dr,1)])
        p, r, f, s = precision_recall_fscore_support(yte, yhat_dr, labels=[0,1,2], zero_division=0)
        for c in range(3):
            pw.writerow([seed, "DRCA-fair-20", c, round(p[c],4), round(r[c],4), round(f[c],4), int(s[c])])

        fh.flush(); pfh.flush()
        summary["per_seed"].append({
            "seed": seed,
            "NC_full_target": round(acc_nc, 4),
            "NC_testsplit": round(acc_nc_tst, 4),
            "KD-DM-20": round(acc_kd, 4),
            "DRCA-fair-20": round(acc_dr, 4),
            "drift_gain_KD_vs_NC_pp": round(gain_kd, 2),
            "drift_gain_DRCA_vs_NC_pp": round(gain_dr, 2),
        })
        print(f"  seed={seed}: NC={acc_nc_tst:.4f}  KD-DM-20={acc_kd:.4f} (+{gain_kd:+.2f}pp)  DRCA-fair-20={acc_dr:.4f} (+{gain_dr:+.2f}pp)")
    fh.close(); pfh.close()
    (OUT / "summary_t8.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nWrote: {raw_csv}, {pclass_csv}, summary_t8.json")


if __name__ == "__main__":
    main()
