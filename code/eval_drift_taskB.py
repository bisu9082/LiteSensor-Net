"""Task B: Cumulative Training Scenario (5-seed).

Protocol:
  For each target batch n in {2, ..., 10}:
    - Source pool: all data from Batches 1...(n-1), concatenated
    - Standardisation: fit on source pool
    - Feature selection: top-64 RF importance on Batch 1 (same as Table 3)
    - NC           : source-only classifier, no adaptation, tested on held-out 30% of Batch n
    - KD-DM-20     : teacher = source model; student fine-tuned on 20% labeled Batch n
                     (chronological), tested on held-out 30%
    - DRCA-fair-20 : same labeled fraction, DRCA mean-shift adaptation

Seeds: 17, 42, 113, 271, 314 (pre-specified, same as Table 3 / Task A)

Usage:
    python run_task_b.py
    python run_task_b.py --seeds 17,42 --batches 2,3,4
"""
from __future__ import annotations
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
from modules import kd_dm as KD
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier

OUT = ROOT / "results" / "task_b"
OUT.mkdir(parents=True, exist_ok=True)


# ── helpers ────────────────────────────────────────────────────────────────
def reshape16x8(X):
    return DL.reshape_for_sensors(X, n_sensors=16, n_feat_per_sensor=8)


def cosine_warmup(ep, total=100, warmup=10, lr_max=3e-3):
    if ep < warmup:
        return lr_max * (ep + 1) / warmup
    t = (ep - warmup) / (total - warmup)
    return lr_max * 0.5 * (1 + math.cos(math.pi * t))


def train_litesensor(Xt, yt, Xv, yv, epochs=100, bs=16, lr_max=3e-3, device="cpu"):
    model = M.LiteSensorNet(
        in_ch=16, n_classes=6, widths=(32, 64, 64),
        dropout=0.30, kernel=3, return_features=True
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=5e-4)
    n = Xt.size(0)
    best_v, best_state = 0.0, None
    for ep in range(epochs):
        for g in opt.param_groups:
            g["lr"] = cosine_warmup(ep, epochs, 10, lr_max)
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            sel = perm[i: i + bs]
            out = model(Xt[sel])
            if isinstance(out, tuple):
                out = out[0]
            loss = F.cross_entropy(out, yt[sel], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            o = model(Xv)
            if isinstance(o, tuple):
                o = o[0]
            va = float((o.argmax(-1) == yv).float().mean())
        if va > best_v:
            best_v = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def evaluate(model, X_te, y_te, device="cpu"):
    model.eval()
    with torch.no_grad():
        out = model(X_te.to(device))
        if isinstance(out, tuple):
            out = out[0]
        preds = out.argmax(-1).cpu().numpy()
    acc = float((preds == y_te.numpy()).mean())
    f1 = float(f1_score(y_te.numpy(), preds, average="macro", zero_division=0))
    return acc, f1


def make_tensor(X_np, y_np, device="cpu"):
    Xt = torch.as_tensor(reshape16x8(X_np), dtype=torch.float32).to(device)
    yt = torch.as_tensor(y_np, dtype=torch.long).to(device)
    return Xt, yt


# ── main ───────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="17,42,113,271,314")
    ap.add_argument("--batches", default="2,3,4,5,6,7,8,9,10")
    ap.add_argument("--epochs_teacher", type=int, default=100)
    ap.add_argument("--epochs_kd", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    target_batches = [int(b) for b in args.batches.split(",")]
    device = args.device

    # Load all batches
    raw_dir = str(ROOT / ".." / "raw" / "gas_drift" / "Dataset")
    batches = DL.load_all_batches(raw_dir, n_batches=10)

    # Use full 128 features reshaped to (16, 8) — same as drift experiments (v3_kd_full)

    # Output CSV
    out_csv = OUT / "raw_results_task_b.csv"
    fh = out_csv.open("w", newline="")
    w = csv.writer(fh)
    w.writerow(["seed", "target_batch", "method", "acc", "macro_f1",
                "n_source", "n_labeled", "n_test"])

    for seed in seeds:
        print(f"\n=== Seed {seed} ===")
        np.random.seed(seed)
        torch.manual_seed(seed)

        for n in target_batches:
            print(f"  Target batch {n} ...", end=" ", flush=True)
            t0 = time.time()

            # ── Build cumulative source (Batches 1...n-1) ──────────────────
            X_src = np.concatenate([batches[i].X for i in range(n - 1)], axis=0)
            y_src = np.concatenate([batches[i].y - 1 for i in range(n - 1)], axis=0)

            # Standardise on source
            mu = X_src.mean(0); sigma = X_src.std(0) + 1e-8
            X_src_n = (X_src - mu) / sigma

            # ── Target batch n: chronological split ─────────────────────────
            b_tgt = batches[n - 1]
            X_tgt = (b_tgt.X - mu) / sigma
            bd = DL.BatchData(n, X_tgt, b_tgt.y, b_tgt.order)
            il, iu, ite = DL.stratified_chronological_split(
                bd,
                target_labeled_fraction=0.20,
                test_holdout_fraction=0.30,
                rng=np.random.default_rng(seed),
            )
            y_tgt = b_tgt.y - 1  # 0-indexed

            # ── Train teacher on cumulative source ─────────────────────────
            Xs_t, ys_t = make_tensor(X_src_n, y_src, device)
            # 80:20 val split from source
            perm = np.random.permutation(len(y_src))
            nv = int(0.20 * len(perm))
            Xv_t, yv_t = make_tensor(X_src_n[perm[:nv]], y_src[perm[:nv]], device)
            Xtr_t, ytr_t = make_tensor(X_src_n[perm[nv:]], y_src[perm[nv:]], device)

            teacher = train_litesensor(
                Xtr_t, ytr_t, Xv_t, yv_t,
                epochs=args.epochs_teacher, device=device
            )

            # ── Test set ────────────────────────────────────────────────────
            Xte_np = X_tgt[ite]; yte_np = y_tgt[ite]
            Xte_t, yte_t = make_tensor(Xte_np, yte_np, device)
            n_test = len(ite)

            # ── NC (no adaptation) ─────────────────────────────────────────
            acc_nc, f1_nc = evaluate(teacher, Xte_t, yte_t, device)
            w.writerow([seed, n, "NC", round(acc_nc, 4), round(f1_nc, 4),
                        len(y_src), 0, n_test])

            # ── KD-DM-20 ───────────────────────────────────────────────────
            import copy
            student = copy.deepcopy(teacher)
            Xl_np = X_tgt[il]; yl_np = y_tgt[il]
            Xu_np = X_tgt[iu] if len(iu) else np.zeros((0, 64), dtype=np.float32)

            Xl_t = torch.as_tensor(reshape16x8(Xl_np), dtype=torch.float32).to(device)
            yl_t = torch.as_tensor(yl_np, dtype=torch.long).to(device)
            Xu_t = torch.as_tensor(reshape16x8(Xu_np), dtype=torch.float32).to(device)

            student, _ = KD.fine_tune_kd_dm(
                teacher=teacher, student=student,
                X_lab=Xl_t, y_lab=yl_t, X_unl=Xu_t,
                epochs=args.epochs_kd, alpha=0.5, T=4.0,
                lr=1e-3, batch_size=16, device=device
            )
            acc_kd, f1_kd = evaluate(student, Xte_t, yte_t, device)
            w.writerow([seed, n, "KD-DM-20", round(acc_kd, 4), round(f1_kd, 4),
                        len(y_src), len(il), n_test])

            # ── DRCA-fair-20 ───────────────────────────────────────────────
            def rf_fn():
                return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)

            # Freeze teacher encoder for feature extraction
            X_src_rs = reshape16x8(X_src_n)
            Xs_rs = torch.as_tensor(X_src_rs, dtype=torch.float32).to(device)
            clf_drca, shift = KD.drca_fair_adapt(
                classifier_fn=rf_fn,
                feature_extractor=teacher,
                X_source=Xs_rs,
                y_source=y_src,
                X_lab_target=torch.as_tensor(reshape16x8(Xl_np), dtype=torch.float32).to(device),
                y_lab_target=yl_np,
                X_unl_target=torch.as_tensor(reshape16x8(Xu_np), dtype=torch.float32).to(device) if len(Xu_np) else torch.zeros((0, 16, 8)),
                device=device,
            )
            # Predict on test set
            teacher.eval()
            with torch.no_grad():
                feat_te = teacher(Xte_t)
                feat_te = (feat_te[1] if isinstance(feat_te, tuple) else feat_te).cpu().numpy()
            feat_te = feat_te + shift
            preds_drca = clf_drca.predict(feat_te)
            acc_drca = float((preds_drca == yte_np).mean())
            f1_drca = float(f1_score(yte_np, preds_drca, average="macro", zero_division=0))
            w.writerow([seed, n, "DRCA-fair-20", round(acc_drca, 4), round(f1_drca, 4),
                        len(y_src), len(il), n_test])

            fh.flush()
            print(f"NC={acc_nc:.3f} KD={acc_kd:.3f} DRCA={acc_drca:.3f} ({time.time()-t0:.0f}s)")

    fh.close()
    print(f"\nSaved → {out_csv}")

    # Summary
    import pandas as pd
    df = pd.read_csv(out_csv)
    print("\n=== Task B Summary ===")
    print(df.groupby("method")["acc"].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
