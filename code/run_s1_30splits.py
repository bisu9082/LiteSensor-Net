"""S1: Reproduce the submitted '30 random splits per batch' protocol.

Per-chunk: 1 target batch × N consecutive splits × ensemble teacher only.
The single-teacher and RF-teacher trends are already established in Combo 2;
this S1 focuses on stabilising the **ensemble teacher mean** with 30 splits/batch.
"""
import argparse, csv, os, sys, time
sys.path.insert(0, ".")
import numpy as np
import torch
from modules import data_loader as DL, models as M, evaluate as EV, training as TR, kd_dm as KD


def reshape16x8(X):
    return DL.reshape_for_sensors(X, n_sensors=16, n_feat_per_sensor=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--split_start", type=int, default=0)
    ap.add_argument("--split_end", type=int, default=10)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs_kd", type=int, default=20)
    args = ap.parse_args()

    OUT = "../data_results/s1_30splits"
    os.makedirs(OUT, exist_ok=True)
    csv_path = os.path.join(OUT, "raw_s1_30splits.csv")
    new = not os.path.exists(csv_path)
    fh = open(csv_path, "a", newline="")
    w = csv.writer(fh)
    if new:
        w.writerow(["seed", "target_batch", "split_idx", "method", "acc", "f1", "n_test", "t_s"])

    batches = DL.load_all_batches("data/raw/gas_drift/Dataset", n_batches=10)
    b1 = batches[0]
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    n_test_b1 = int(0.30 * len(b1.y))
    Xtr_b1, ytr_b1 = b1.X[:len(b1.y)-n_test_b1], b1.y[:len(b1.y)-n_test_b1]
    mu = Xtr_b1.mean(0); sigma = Xtr_b1.std(0)+1e-8

    # Load cached ensemble teacher (combo2 has it)
    cache_dir = "../data_results/combo2_strong_teacher/_cache"
    if not os.path.exists(cache_dir):
        cache_dir = os.path.join(OUT, "_cache")
        os.makedirs(cache_dir, exist_ok=True)

    # Train (or load) 3-member ensemble teacher
    Xb1_std = (b1.X - mu) / sigma
    idx_v = np.random.permutation(len(ytr_b1))
    v = int(0.20 * len(idx_v))
    Xtr_lite = reshape16x8(Xb1_std[idx_v[v:]])
    ytr_lite = torch.as_tensor(ytr_b1[idx_v[v:]]-1, dtype=torch.long)
    Xv_lite = reshape16x8(Xb1_std[idx_v[:v]])
    yv_lite = torch.as_tensor(ytr_b1[idx_v[:v]]-1, dtype=torch.long)
    Xtr_lite_t = torch.as_tensor(Xtr_lite, dtype=torch.float32)
    Xv_lite_t = torch.as_tensor(Xv_lite, dtype=torch.float32)

    members = []
    for k, sd in enumerate([args.seed, args.seed*100+1, args.seed*100+2]):
        cp = os.path.join(cache_dir, f"teacher_ens_s{args.seed}_m{k}.pt")
        m_ = M.LiteSensorNet(in_ch=16, n_classes=6, widths=(32,64,64), dropout=0.30, kernel=3, return_features=True)
        if os.path.exists(cp):
            m_.load_state_dict(torch.load(cp))
        else:
            torch.manual_seed(sd); np.random.seed(sd)
            res = TR.train_supervised(m_, Xtr_lite_t, ytr_lite, Xv_lite_t, yv_lite,
                                       epochs=100, lr=3e-3, batch_size=32, device="cpu")
            m_.load_state_dict(res.best_state)
            torch.save(m_.state_dict(), cp)
        members.append(m_)
    print(f"[ensemble] 3 members ready")

    # Wrap as ensemble forward
    class EnsT(torch.nn.Module):
        def __init__(self, ms):
            super().__init__(); self.ms = torch.nn.ModuleList(ms)
        def forward(self, x):
            outs = [m(x) for m in self.ms]
            avg_l = torch.stack([o[0] for o in outs], 0).mean(0)
            avg_f = torch.stack([o[1] for o in outs], 0).mean(0)
            return (avg_l, avg_f)
    teacher = EnsT(members)
    teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)

    # Target batch
    b_tgt = batches[args.batch - 1]
    X_b = (b_tgt.X - mu) / sigma
    y_b = b_tgt.y - 1

    t_start = time.time()
    for split_idx in range(args.split_start, args.split_end):
        rng = np.random.default_rng(args.seed*1000 + args.batch*100 + split_idx)
        il, iu, ite = DL.stratified_random_split(
            DL.BatchData(args.batch, X_b, b_tgt.y, b_tgt.order),
            target_labeled_fraction=0.20, test_holdout_fraction=0.30, rng=rng,
        )
        if len(il) == 0: continue
        Xl = reshape16x8(X_b[il]); yl = torch.as_tensor(b_tgt.y[il]-1, dtype=torch.long)
        Xu = reshape16x8(X_b[iu]) if len(iu) else np.zeros((0,16,8), dtype=np.float32)
        Xte = reshape16x8(X_b[ite]); yte = y_b[ite]

        student = M.LiteSensorNet(in_ch=16, n_classes=6, widths=(32,64,64), dropout=0.30, kernel=3, return_features=True)
        student.load_state_dict(members[0].state_dict())   # warm-start from member 0
        student, _ = KD.fine_tune_kd_dm(
            teacher, student,
            torch.as_tensor(Xl, dtype=torch.float32), yl,
            torch.as_tensor(Xu, dtype=torch.float32),
            epochs=args.epochs_kd, alpha=0.7, T=2.0, lr=2e-3, batch_size=64, device="cpu",
        )
        yhat = TR.predict(student, Xte, device="cpu")
        acc = EV.accuracy(yte, yhat); f1 = EV.macro_f1(yte, yhat)
        w.writerow([args.seed, args.batch, split_idx, "KD-DM-20-ens", round(acc,4), round(f1,4), len(yte), 0])
        fh.flush()
    print(f"B{args.batch} splits {args.split_start}-{args.split_end-1}: done in {time.time()-t_start:.1f}s")
    fh.close()


if __name__ == "__main__":
    main()
