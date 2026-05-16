"""Combo 2 — Strong-teacher reproduction of the submitted protocol.

Goal: close the residual ~20 pp gap between 78.7% (protocol-matched reproduction)
and the originally submitted 99.0% by combining:
    A1  random within-batch 70:30 partitioning  (submitted protocol)
    A2  teacher 100 epochs                       (currently 30)
    A3  KD-DM 30 epochs (vs 25)
    A4  ensemble teacher (3 LiteSensor seeds, logit average)
    A5  RF-as-teacher KD (RF probabilities used as soft targets)

Each chunk = 1 target batch × 1 seed × 4 teacher conditions × 5 random splits.
Estimated 30 s/chunk on a 2-core sandbox CPU.

Output:
    upload/data_results/combo2_strong_teacher/raw_combo2.csv
"""
from __future__ import annotations
import argparse, csv, math, sys, time, copy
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

OUT = ROOT / "upload" / "data_results" / "combo2_strong_teacher" \
      if (ROOT / "upload").exists() else \
      ROOT.parent / "data_results" / "combo2_strong_teacher"
if not OUT.parent.exists():
    OUT = ROOT / "results" / "combo2_strong_teacher"
OUT.mkdir(parents=True, exist_ok=True)

CACHE_DIR = OUT / "_cache"; CACHE_DIR.mkdir(exist_ok=True)
def _cache_path(seed, kind, idx=None):
    name = f"teacher_{kind}_s{seed}" + (f"_m{idx}" if idx is not None else "") + ".pt"
    return CACHE_DIR / name


def reshape16x8(X):
    return DL.reshape_for_sensors(X, n_sensors=16, n_feat_per_sensor=8)


def train_teacher(Xtr, ytr, Xv, yv, epochs=100, bs=32, lr=3e-3, seed=17, device="cpu"):
    torch.manual_seed(seed); np.random.seed(seed)
    teacher = M.LiteSensorNet(in_ch=16, n_classes=6,
                                widths=(32,64,64), dropout=0.30, kernel=3,
                                return_features=True)
    res = TR.train_supervised(teacher, Xtr, ytr, Xv, yv,
                              epochs=epochs, lr=lr, batch_size=bs, device=device)
    teacher.load_state_dict(res.best_state)
    return teacher


class EnsembleTeacher(torch.nn.Module):
    """Logit-averaging ensemble of multiple teachers (A4)."""
    def __init__(self, members):
        super().__init__()
        self.members = torch.nn.ModuleList(members)
    def forward(self, x):
        logits_list = []
        feats_list = []
        for m in self.members:
            out = m(x)
            if isinstance(out, tuple):
                logits_list.append(out[0]); feats_list.append(out[1])
            else:
                logits_list.append(out); feats_list.append(None)
        avg_logits = torch.stack(logits_list, 0).mean(0)
        avg_feats = (torch.stack([f for f in feats_list if f is not None], 0).mean(0)
                     if any(f is not None for f in feats_list) else None)
        return (avg_logits, avg_feats) if avg_feats is not None else avg_logits


class RFTeacher(torch.nn.Module):
    """Wrap a fitted sklearn RF so it produces (log)its + features compatible with KD-DM (A5).

    The 'features' are the RF leaf-node embedding (averaged across trees) — a fixed,
    teacher-anchored representation that the LiteSensor student is asked to match.
    """
    def __init__(self, rf, mu, sigma, feat_dim=64):
        super().__init__()
        self.rf = rf; self.mu = mu; self.sigma = sigma; self.feat_dim = feat_dim
    def forward(self, x_chw):
        # x_chw: (N, 16, 8) → flatten to (N, 128)
        if x_chw.ndim == 3:
            x = x_chw.reshape(x_chw.shape[0], -1)
        else:
            x = x_chw
        xn = x.cpu().numpy()
        # un-standardise? RF was trained on raw → user must apply standardisation outside
        proba = self.rf.predict_proba(xn).astype(np.float32)
        # log-prob as "logits" with a temperature-friendly scale
        logits = torch.from_numpy(np.log(proba + 1e-8))
        return logits, None  # no feature distillation for RF


def predict_logits_torch(model, X, bs=256):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.as_tensor(X[i:i+bs], dtype=torch.float32)
            o = model(xb)
            if isinstance(o, tuple): o = o[0]
            outs.append(o.cpu().numpy())
    return np.concatenate(outs)


def predict_argmax(model, X, bs=256):
    return predict_logits_torch(model, X, bs).argmax(axis=-1)


def fine_tune_kd_random(teacher, X_lab, y_lab, X_unl, epochs=30,
                          alpha=0.7, T=2.0, lr=2e-3, bs=64, device="cpu"):
    """KD-DM fine-tune, same as kd_dm.fine_tune_kd_dm but accepts numpy arrays for convenience."""
    student = M.LiteSensorNet(in_ch=16, n_classes=6, widths=(32,64,64),
                                dropout=0.30, kernel=3, return_features=True)
    # warm-start from a LiteSensor teacher if architecture matches
    if hasattr(teacher, 'encoder') and hasattr(teacher, 'head'):
        try:
            student.load_state_dict(teacher.state_dict())
        except Exception:
            pass   # ensemble or wrapped teacher → keep random init
    teacher = teacher.to(device).eval()
    student = student.to(device).train()
    for p in teacher.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)

    Xl = torch.as_tensor(X_lab, dtype=torch.float32, device=device)
    yl = torch.as_tensor(y_lab, dtype=torch.long, device=device)
    Xu = torch.as_tensor(X_unl, dtype=torch.float32, device=device) if len(X_unl) else \
         torch.zeros(0, 16, 8, dtype=torch.float32, device=device)

    X_all = torch.cat([Xl, Xu], dim=0)
    n_lab = Xl.size(0)
    y_all = torch.cat([yl, torch.zeros(Xu.size(0), dtype=torch.long, device=device)])
    mask_lab = torch.cat([torch.ones(n_lab, dtype=torch.bool, device=device),
                          torch.zeros(Xu.size(0), dtype=torch.bool, device=device)])

    n = X_all.size(0)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            sel = perm[i:i+bs]
            xb = X_all[sel]; yb = y_all[sel]; mb = mask_lab[sel]
            t_out = teacher(xb)
            t_logits = t_out[0] if isinstance(t_out, tuple) else t_out
            s_out = student(xb)
            s_logits = s_out[0] if isinstance(s_out, tuple) else s_out
            if mb.any():
                ce = F.cross_entropy(s_logits[mb], yb[mb])
            else:
                ce = torch.tensor(0.0, device=device)
            p_t = F.log_softmax(t_logits.detach() / T, dim=-1)
            p_s = F.log_softmax(s_logits / T, dim=-1)
            kd = F.kl_div(p_s, p_t, reduction="batchmean", log_target=True) * (T * T)
            loss = alpha * ce + (1 - alpha) * kd
            opt.zero_grad(); loss.backward(); opt.step()
    return student


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=None,
                    help="target batch (2..10). If unset, do all 9 batches sequentially")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--n_splits", type=int, default=5,
                    help="random partitions per target batch (paper says 30; sandbox-friendly default 5)")
    ap.add_argument("--epochs_teacher", type=int, default=100)
    ap.add_argument("--epochs_kd", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    raw_dir = ROOT / "data" / "raw" / "gas_drift" / "Dataset"
    if not raw_dir.exists():
        raw_dir = ROOT.parent / "data" / "raw" / "gas_drift" / "Dataset"
    batches = DL.load_all_batches(str(raw_dir), n_batches=10)
    b1 = batches[0]
    target_batches = [args.batch] if args.batch else list(range(2, 11))

    out_csv = OUT / "raw_combo2.csv"
    fh = out_csv.open("a", newline="")
    w = csv.writer(fh)
    if out_csv.stat().st_size == 0:
        w.writerow(["seed","target_batch","split_idx","teacher","method","acc","f1","n_test","t_s"])

    # ---- Source standardisation & val splits (fixed per seed) ----
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    n_test_b1 = int(0.30 * len(b1.y))
    Xtr_b1, ytr_b1 = b1.X[:len(b1.y)-n_test_b1], b1.y[:len(b1.y)-n_test_b1]
    mu = Xtr_b1.mean(0); sigma = Xtr_b1.std(0) + 1e-8
    Xb1_std = (b1.X - mu) / sigma
    idx_v = np.random.permutation(len(ytr_b1))
    v = int(0.20 * len(idx_v))
    Xtr_lite = reshape16x8(Xb1_std[idx_v[v:]])
    ytr_lite = torch.as_tensor(ytr_b1[idx_v[v:]] - 1, dtype=torch.long)
    Xv_lite = reshape16x8(Xb1_std[idx_v[:v]])
    yv_lite = torch.as_tensor(ytr_b1[idx_v[:v]] - 1, dtype=torch.long)
    Xtr_lite_t = torch.as_tensor(Xtr_lite, dtype=torch.float32)
    Xv_lite_t = torch.as_tensor(Xv_lite, dtype=torch.float32)

    # ---- A2: Single LiteSensor teacher 100 epochs ----
    print(f"[teacher-single]"), 
    cp = _cache_path(args.seed, "single")
    if cp.exists():
        teacher_single = M.LiteSensorNet(in_ch=16, n_classes=6, widths=(32,64,64), dropout=0.30, kernel=3, return_features=True)
        teacher_single.load_state_dict(torch.load(cp))
        print(f"  loaded from cache: {cp.name}")
    else:
        t0 = time.time()
        teacher_single = train_teacher(Xtr_lite_t, ytr_lite, Xv_lite_t, yv_lite,
                                        epochs=args.epochs_teacher, bs=32, lr=3e-3,
                                        seed=args.seed, device=args.device)
        torch.save(teacher_single.state_dict(), cp)
        print(f"  trained ({time.time()-t0:.1f}s) and cached")

    # ---- A4: Ensemble teacher (3 seeds) ----
    print(f"[teacher-ensemble]"), 
    members = []
    for k, sd in enumerate([args.seed, args.seed*100+1, args.seed*100+2]):
        cp = _cache_path(args.seed, "ens", idx=k)
        m_ = M.LiteSensorNet(in_ch=16, n_classes=6, widths=(32,64,64), dropout=0.30, kernel=3, return_features=True)
        if cp.exists():
            m_.load_state_dict(torch.load(cp))
        else:
            t0 = time.time()
            m_ = train_teacher(Xtr_lite_t, ytr_lite, Xv_lite_t, yv_lite,
                                epochs=args.epochs_teacher, bs=32, lr=3e-3, seed=sd,
                                device=args.device)
            torch.save(m_.state_dict(), cp)
            print(f"  member {k} trained ({time.time()-t0:.1f}s)")
        members.append(m_)
    teacher_ensemble = EnsembleTeacher(members)

    # ---- A5: RF teacher (train on raw 128 features, no standardisation, RF handles it) ----
    print(f"[teacher-rf]"), 
    import joblib
    cp = _cache_path(args.seed, "rf"); cp = cp.with_suffix(".joblib")
    if cp.exists():
        rf = joblib.load(cp)
        print(f"  loaded RF from cache")
    else:
        t0 = time.time()
        Xtr_rf = b1.X[idx_v[v:]]
        ytr_rf = ytr_b1[idx_v[v:]]
        rf = RandomForestClassifier(n_estimators=100, random_state=args.seed, n_jobs=-1).fit(Xtr_rf, ytr_rf)
        joblib.dump(rf, cp)
        print(f"  trained ({time.time()-t0:.1f}s)")

    # ---- For each target batch × split × teacher condition ----
    for bid in target_batches:
        b_tgt = batches[bid-1]
        X_b_std = (b_tgt.X - mu) / sigma
        y_b = b_tgt.y - 1

        for split_idx in range(args.n_splits):
            rng = np.random.default_rng(args.seed * 1000 + bid * 100 + split_idx)
            il, iu, ite = DL.stratified_random_split(
                DL.BatchData(bid, X_b_std, b_tgt.y, b_tgt.order),
                target_labeled_fraction=0.20, test_holdout_fraction=0.30, rng=rng,
            )
            Xte_chw = reshape16x8(X_b_std[ite]); yte = y_b[ite]
            Xte_t = torch.as_tensor(Xte_chw, dtype=torch.float32)

            # NC: single teacher direct
            yhat_nc = predict_argmax(teacher_single, Xte_chw)
            w.writerow([args.seed, bid, split_idx, "single", "NC",
                        round(EV.accuracy(yte, yhat_nc),4),
                        round(EV.macro_f1(yte, yhat_nc),4), len(yte), 0])

            # Conditions A2 / A4 / A5
            for tag, teacher in [("single", teacher_single),
                                  ("ensemble", teacher_ensemble),
                                  ("rf", "rf-handle")]:
                t0 = time.time()
                if tag == "rf":
                    # KD with RF logits as soft targets — manual loop
                    student = M.LiteSensorNet(in_ch=16, n_classes=6, widths=(32,64,64),
                                                dropout=0.30, kernel=3, return_features=True)
                    # warm-start from single teacher
                    student.load_state_dict(teacher_single.state_dict())
                    opt = torch.optim.AdamW(student.parameters(), lr=2e-3, weight_decay=1e-4)
                    # labeled + unlabeled
                    Xl_chw = reshape16x8(X_b_std[il]); yl_arr = b_tgt.y[il] - 1
                    Xu_chw = reshape16x8(X_b_std[iu]) if len(iu) else np.zeros((0,16,8), dtype=np.float32)
                    Xall_chw = np.concatenate([Xl_chw, Xu_chw], 0)
                    yall_arr = np.concatenate([yl_arr, np.zeros(len(Xu_chw), dtype=np.int64)])
                    mask_arr = np.concatenate([np.ones(len(Xl_chw), dtype=bool),
                                                 np.zeros(len(Xu_chw), dtype=bool)])
                    # RF teacher soft targets on these samples
                    Xall_raw_unstd = X_b_std[np.concatenate([il, iu])] * sigma + mu  # un-standardise for RF
                    proba_t_raw = rf.predict_proba(Xall_raw_unstd).astype(np.float32)
                    proba_t = np.full((proba_t_raw.shape[0], 6), 1e-8, dtype=np.float32)
                    for i_c, c in enumerate(rf.classes_):
                        proba_t[:, int(c)-1] = proba_t_raw[:, i_c]
                    soft_t = torch.from_numpy(np.log(proba_t + 1e-8))
                    Xall_t = torch.as_tensor(Xall_chw, dtype=torch.float32)
                    yall_t = torch.as_tensor(yall_arr, dtype=torch.long)
                    mask_t = torch.as_tensor(mask_arr)
                    n = Xall_t.size(0)
                    T = 2.0; alpha = 0.5
                    for ep in range(args.epochs_kd):
                        perm = torch.randperm(n)
                        for i in range(0, n, 64):
                            sel = perm[i:i+64]
                            s_logits, _ = student(Xall_t[sel])
                            mb = mask_t[sel]
                            ce = F.cross_entropy(s_logits[mb], yall_t[sel][mb]) if mb.any() else torch.tensor(0.0)
                            p_t = F.log_softmax(soft_t[sel] / T, dim=-1)
                            p_s = F.log_softmax(s_logits / T, dim=-1)
                            kd = F.kl_div(p_s, p_t, reduction="batchmean", log_target=True) * (T*T)
                            (alpha * ce + (1-alpha) * kd).backward()
                            opt.step(); opt.zero_grad()
                    yhat = predict_argmax(student, Xte_chw)
                else:
                    Xl_chw = reshape16x8(X_b_std[il]); yl_arr = b_tgt.y[il] - 1
                    Xu_chw = reshape16x8(X_b_std[iu]) if len(iu) else np.zeros((0,16,8), dtype=np.float32)
                    student = fine_tune_kd_random(teacher, Xl_chw, yl_arr, Xu_chw,
                                                    epochs=args.epochs_kd, alpha=0.7, T=2.0,
                                                    lr=2e-3, bs=64, device=args.device)
                    yhat = predict_argmax(student, Xte_chw)
                dt = time.time() - t0
                acc = EV.accuracy(yte, yhat); f1 = EV.macro_f1(yte, yhat)
                w.writerow([args.seed, bid, split_idx, tag, "KD-DM-20",
                            round(acc,4), round(f1,4), len(yte), round(dt,1)])
                fh.flush()
                print(f"  B{bid} split={split_idx} teacher={tag}: acc={acc:.4f} ({dt:.1f}s)")
    fh.close()
    print(f"\nDone. Output: {out_csv}")


if __name__ == "__main__":
    main()
