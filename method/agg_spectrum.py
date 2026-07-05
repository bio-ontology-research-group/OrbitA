#!/usr/bin/env python3
"""Aggregate the has-a-repeat V-spectrum: per V, vanilla cosine-to-exact + escape rate,
orbit escape rate, and the benefit. Tests theory prediction: benefit rises as cosine falls."""
import glob, os, re, math
import numpy as np

ROOT = os.path.expanduser("~/Git/hott-nesy-learning/method/runs_orbit")
THR = 0.70  # label-acc escape threshold (balanced has-a-repeat: chance 0.5)
NC = 10

def tag_for(V):
    t = f"n4_K64_M16" + (f"_V{V}" if V != NC else "") + "_bal_b0.01anneal"
    return t

def label_acc(npz):
    d = np.load(npz); P = d["p_hasrep"]; lab = d["label"]
    return float(((P > 0.5).astype(int) == lab).mean())

def escape_rate(tagdir, method):
    accs = [label_acc(p) for p in sorted(glob.glob(f"{tagdir}/preds/{method}_seed*.npz"))]
    if not accs: return float("nan"), 0
    return sum(a > THR for a in accs) / len(accs), len(accs)

def vanilla_cos(tagdir):
    cs = []
    for lg in sorted(glob.glob(f"{tagdir}/logs/rloo_seed*.log")):
        for line in open(lg):
            m = re.match(r"epoch 1\t.*cos_mean ([0-9.\-]+)", line)
            if m: cs.append(float(m.group(1)))
    return float(np.mean(cs)) if cs else float("nan")

print(f"{'V':>3} {'|G|=V!':>10} {'van_cos':>8} {'van_escape':>11} {'orbit_escape':>13} {'benefit':>8}  n")
rows = []
for V in [4,5,6,7,8,9,10]:
    tagdir = os.path.join(ROOT, tag_for(V))
    if not os.path.isdir(tagdir):
        print(f"{V:>3}  (no run dir: {tag_for(V)})"); continue
    cos = vanilla_cos(tagdir)
    ve, n = escape_rate(tagdir, "rloo")
    oe, _ = escape_rate(tagdir, "rloo_orbit")
    ben = oe - ve
    rows.append((V, math.factorial(V), cos, ve, oe, ben))
    print(f"{V:>3} {math.factorial(V):>10} {cos:>8.3f} {ve*100:>10.0f}% {oe*100:>12.0f}% {ben*100:>+7.0f}%  {n}")

if rows:
    import csv
    with open(os.path.expanduser("~/logs/spectrum.csv"), "w") as f:
        w = csv.writer(f); w.writerow(["V","G","van_cos","van_escape","orbit_escape","benefit"])
        w.writerows(rows)
    print("\nsaved ~/logs/spectrum.csv")
    print("PREDICTION CHECK: benefit should be ~0 at high van_cos (low V) and rise as van_cos falls.")
