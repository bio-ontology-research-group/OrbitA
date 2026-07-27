"""Final Stage-2 Hamiltonicity table (V=8, m=9). From saved preds in runs_ham_s2/, per config:
test accuracy (plain = fraction correct, mean+-std over 16 seeds), escape fraction (seeds reaching
test acc > 0.7; a majority-class predictor scores 0.5), best-val epoch, and program-call count per
gradient step per instance: K for rloo/orbit (the M relabelings share the reward, Prop. 4), K*n*V for
indecater (per-concept enumeration). n = 2*m_edges = 18, V = 8."""
import glob, os, json
import numpy as np

N, V = 18, 8           # concept positions (2*m_edges), values
ESCAPE = 0.70
ROOT = "runs_ham_s2"

CONFIGS = [("rloo", 16, 0), ("rloo", 64, 0), ("rloo", 256, 0),
           ("indecater", 16, 0), ("indecater", 64, 0), ("indecater", 256, 0),
           ("orbit", 16, 64), ("orbit", 64, 64)]


def plain_acc(f):
    d = np.load(f); return float((d["pred_label"].ravel() == d["true_label"].ravel()).mean())


def prog_calls(method, K):
    return K * N * V if method == "indecater" else K       # Prop 4: orbit stays at K


rows = []
for method, K, M in CONFIGS:
    d = f"{ROOT}/{method}_K{K}_M{M}"
    fs = sorted(glob.glob(f"{d}/*seed*preds*.npz"))
    if not fs:
        rows.append(dict(method=method, K=K, M=M, n=0)); continue
    accs = np.array([plain_acc(f) for f in fs])
    eps = [int(np.load(f)["epoch"]) for f in fs if "epoch" in np.load(f).files]
    rows.append(dict(method=method, K=K, M=M, n=len(fs),
                     acc_mean=round(float(accs.mean()), 3), acc_std=round(float(accs.std()), 3),
                     escape=round(float((accs > ESCAPE).mean()), 3),
                     acc_max=round(float(accs.max()), 3),
                     bestval_med=int(np.median(eps)) if eps else -1,
                     calls=prog_calls(method, K)))

print(f"{'method':10s} {'K':>4s} {'M':>3s} | {'test acc':>14s} {'escape':>7s} {'max':>5s} "
      f"{'prog/step':>9s} {'bestval_ep':>10s} {'n':>3s}")
for r in rows:
    if r["n"] == 0:
        print(f"{r['method']:10s} {r['K']:>4d} {r['M']:>3d} | (no preds)"); continue
    print(f"{r['method']:10s} {r['K']:>4d} {r['M']:>3d} | {r['acc_mean']:.3f}+-{r['acc_std']:.3f}   "
          f"{r['escape']:.2f}   {r['acc_max']:.2f}  {r['calls']:>8d}   {r['bestval_med']:>8d}  {r['n']:>3d}")
json.dump(rows, open(f"{ROOT}/ham_table.json", "w"), indent=1)
print(f"\nWROTE {ROOT}/ham_table.json")
