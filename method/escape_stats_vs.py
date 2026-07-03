"""Collapse/escape rate vs value support V (|G|=V!) at n=4, beta=0.01 — the symmetry-size figure."""
import os
import numpy as np


def stats(d, meth, seeds=10):
    accs = []
    for s in range(seeds):
        f = f"{d}/{meth}_seed{s}.npz"
        if not os.path.exists(f):
            return None
        z = np.load(f); p = z["p_hasrep"]; y = z["label"]
        accs.append(float(((p > 0.5).astype(int) == y).mean()))
    accs = np.array(accs); L = accs > 0.7
    la = accs[L].mean() if L.any() else float("nan")
    return int(L.sum()), la


def dpath(V):   # V=10 has no _V suffix in the tag
    return "runs_orbit/n4_K64_M32_bal_b0.01/preds" if V == 10 else \
           f"runs_orbit/n4_K64_M32_V{V}_bal_b0.01/preds"


print("escape/10 (learned acc) vs value support V  [n=4, beta=0.01, |G|=V!]:")
for meth in ["rloo", "rloo_orbit"]:
    cells = []
    for V in [4, 5, 6, 7, 8, 10]:
        r = stats(dpath(V), meth)
        cells.append(f"V{V:<2d} " + (f"{r[0]:2d}/10({r[1]:.2f})" if r else "  -  "))
    print(f"  {meth:11s}: " + " | ".join(cells))
