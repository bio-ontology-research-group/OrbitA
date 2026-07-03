"""Escape-rate + per-outcome (learned vs collapsed) acc/ECE from saved orbit-RLOO predictions."""
import numpy as np


def ece(p, y, nb=15):
    conf = np.where(p > 0.5, p, 1 - p); corr = ((p > 0.5).astype(int) == y).astype(float)
    e = 0.0; edges = np.linspace(0, 1, nb + 1)
    for b in range(nb):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.any():
            e += m.mean() * abs(conf[m].mean() - corr[m].mean())
    return float(e)


def mm(a):
    return f"{a.mean():.3f}" if len(a) else "  -  "


NS = [4, 5, 6]; SEEDS = 10
FMT = "runs_orbit/n{n}_K64_M32_bal/preds/{meth}_seed{s}.npz"
for n in NS:
    print(f"=== n={n} balanced ({SEEDS} seeds), majority 0.50, learn-threshold acc>0.7 ===")
    for meth in ["rloo", "rloo_orbit"]:
        accs, eces = [], []
        for s in range(SEEDS):
            d = np.load(FMT.format(n=n, meth=meth, s=s)); p = d["p_hasrep"]; y = d["label"]
            accs.append(float(((p > 0.5).astype(int) == y).mean())); eces.append(ece(p, y))
        accs = np.array(accs); eces = np.array(eces); L = accs > 0.7
        print(f"  {meth:11s} escape {L.sum():2d}/{SEEDS} | "
              f"learned: acc {mm(accs[L])} ECE {mm(eces[L])} | "
              f"collapsed: acc {mm(accs[~L])} ECE {mm(eces[~L])}")
