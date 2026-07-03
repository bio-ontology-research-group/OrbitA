"""Orbit-RLOO escape rate across small fixed beta {0, 0.01, 0.02, 0.03}."""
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


def stats(d, meth="rloo_orbit", seeds=10):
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


print("orbit-RLOO escape/10 (learned acc, ECE) by beta:")
for n in [4, 5, 6]:
    cells = []
    for tag, d in [("b0", f"runs_orbit/n{n}_K64_M32_bal/preds"),
                   ("b.01", f"runs_orbit/n{n}_K64_M32_bal_b0.01/preds"),
                   ("b.02", f"runs_orbit/n{n}_K64_M32_bal_b0.02/preds"),
                   ("b.03", f"runs_orbit/n{n}_K64_M32_bal_b0.03/preds")]:
        r = stats(d)
        cells.append(f"{tag} " + (f"{r[0]:2d}/10({r[1]:.2f})" if r else "  -  "))
    print(f"  n={n}: " + " | ".join(cells))
