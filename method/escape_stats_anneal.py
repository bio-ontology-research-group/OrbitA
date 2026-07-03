"""Escape rate: beta=0 baseline vs 0.03-fixed vs annealed 0.1->0 and 0.3->0."""
import os
import numpy as np


def ece(p, y, nb=15):
    conf = np.where(p > 0.5, p, 1 - p); corr = ((p > 0.5).astype(int) == y).astype(float)
    e = 0.0; edges = np.linspace(0, 1, nb + 1)
    for b in range(nb):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.any():
            e += m.mean() * abs(conf[m].mean() - corr[m].mean())
    return float(e)


def stats(d, meth, seeds=10):
    accs, eces = [], []
    for s in range(seeds):
        f = f"{d}/{meth}_seed{s}.npz"
        if not os.path.exists(f):
            return None
        z = np.load(f); p = z["p_hasrep"]; y = z["label"]
        accs.append(float(((p > 0.5).astype(int) == y).mean())); eces.append(ece(p, y))
    accs = np.array(accs); eces = np.array(eces); L = accs > 0.7
    la = accs[L].mean() if L.any() else float("nan")
    le = eces[L].mean() if L.any() else float("nan")
    return int(L.sum()), la, le


for n in [4, 5, 6]:
    print(f"=== n={n} balanced: escape/10 (learned acc, ECE) ===")
    dirs = [("beta0     ", f"runs_orbit/n{n}_K64_M32_bal/preds"),
            ("0.03fixed ", f"runs_orbit/n{n}_K64_M32_bal_b0.03/preds"),
            ("0.1->0    ", f"runs_orbit/n{n}_K64_M32_bal_b0.1anneal/preds"),
            ("0.3->0    ", f"runs_orbit/n{n}_K64_M32_bal_b0.3anneal/preds")]
    for tag, d in dirs:
        row = f"  {tag}"
        for meth in ["rloo", "rloo_orbit"]:
            r = stats(d, meth)
            row += f" | {meth:10s} " + (f"{r[0]:2d}/10 (acc {r[1]:.3f} ECE {r[2]:.3f})" if r else "   -   ")
        print(row)
