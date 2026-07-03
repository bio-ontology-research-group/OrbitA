"""Control: vanilla vs orbit at beta=0.01 across n (is orbit necessary? does it scale?)."""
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


print("escape/10 (learned acc) at beta=0.01 — vanilla vs orbit:")
for meth in ["rloo", "rloo_orbit"]:
    cells = []
    for n in [4, 5, 6, 7, 8]:
        r = stats(f"runs_orbit/n{n}_K64_M32_bal_b0.01/preds", meth)
        cells.append(f"n{n} " + (f"{r[0]:2d}/10({r[1]:.2f})" if r else "  -  "))
    print(f"  {meth:11s}: " + " | ".join(cells))
