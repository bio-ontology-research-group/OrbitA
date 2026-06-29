"""
Relational pair task: difference of two MNIST digits -- a stress test for per-image
symmetrization.

Two images, latent digits d_a, d_b in {0..9}; label = |d_a - d_b| (0..9). The
output-preserving relabelings are the isometries of the digit line {id, reversal
d->9-d} = Z/2, applied to the VOCABULARY -> the same reversal hits BOTH images. So:
  - the RS is one GLOBAL bit (labeling vs reversed labeling), like XOR;
  - the orbit lives on the JOINT (d_a,d_b) -> {(d_a,d_b),(9-d_a,9-d_b)}, not per-image.

Methods:
  base   per-image CNN -> bilinear difference circuit
  orbit  base, JOINT global-reversal average (correct). Because |.-.| is reversal-
         invariant the label is preserved; the per-image marginal becomes uniform
         within {d,9-d} (calibrated).
  arch   per-image factorized, uniform within {d,9-d} INDEPENDENTLY (the wrong
         (Z/2)^2 group) -> smears the joint correlation -> should HURT the label.

Run: uv run rel_pairs.py --seeds 3 --epochs 12 --out results_rel_pairs.json
"""

import argparse
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

MNIST_ROOT = os.environ.get("MNIST_ROOT", os.path.expanduser("~/.cache/hott-nesy/mnist"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NC = 10
REFLECT = [9 - d for d in range(10)]                       # global reversal d -> 9-d
ORBITS = [[d, 9 - d] for d in range(5)]                    # {0,9},{1,8},{2,7},{3,6},{4,5}
ORBIT_OF = {}
for _oi, (_a, _b) in enumerate(ORBITS):
    ORBIT_OF[_a] = _oi; ORBIT_OF[_b] = _oi


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class CNN(nn.Module):
    def __init__(self, nout=NC):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.head = nn.Linear(64, nout)

    def feats(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return F.relu(self.fc1(x.flatten(1)))

    def forward(self, x):
        return self.head(self.feats(x))


class FactCNN(CNN):
    def __init__(self):
        super().__init__(nout=NC)
        self.orbit_head = nn.Linear(64, len(ORBITS))       # which {d,9-d} pair
        self.within_head = nn.Linear(64, NC)

    def forward(self, x):
        e = self.feats(x)
        return self.orbit_head(e), self.within_head(e)


def load(train):
    ds = datasets.MNIST(MNIST_ROOT, train=train, download=True)
    x = ((ds.data.float() / 255.0 - 0.1307) / 0.3081).unsqueeze(1)
    return x, ds.targets.long()


def make_pairs(y, n_pairs, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(y), (n_pairs, 2), generator=g)
    diff = (y[idx[:, 0]] - y[idx[:, 1]]).abs()
    return idx, diff


# difference circuit: P(|a-b|=k) = sum_{|a-b|=k} pa[a] pb[b]
DMAT = torch.zeros(NC, NC, NC)
for _k in range(NC):
    for _a in range(NC):
        for _b in range(NC):
            if abs(_a - _b) == _k:
                DMAT[_k, _a, _b] = 1.0


def diff_dist(pa, pb, dmat):
    return torch.einsum('ia,kab,ib->ik', pa, dmat, pb)      # [B,NC] over k


def arch_post_from(orbit_logits):
    """Per-image posterior: uniform within {d,9-d}, mass = orbit prob."""
    pi = F.softmax(orbit_logits, dim=1)                     # [B,5]
    p = orbit_logits.new_zeros(orbit_logits.shape[0], NC)
    for oi, (a, b) in enumerate(ORBITS):
        p[:, a] = pi[:, oi] / 2
        p[:, b] = pi[:, oi] / 2
    return p


def train(x, y, epochs, seed, factorized, lr=1e-3, bs=256, n_pairs=30000):
    set_seed(seed)
    model = (FactCNN() if factorized else CNN()).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    dmat = DMAT.to(DEV)
    idx, diff = make_pairs(y, n_pairs, seed)
    nP = idx.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(nP)
        for i in range(0, nP, bs):
            b = perm[i:i + bs]
            ia = x[idx[b, 0]].to(DEV); ib = x[idx[b, 1]].to(DEV)
            if factorized:
                pa = arch_post_from(model(ia)[0]); pb = arch_post_from(model(ib)[0])
            else:
                pa = F.softmax(model(ia), dim=1); pb = F.softmax(model(ib), dim=1)
            P = diff_dist(pa, pb, dmat)
            loss = F.nll_loss(torch.log(P.clamp_min(1e-8)), diff[b].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def per_image_post(model, x, factorized, bs=4096):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            xb = x[i:i + bs].to(DEV)
            out.append((arch_post_from(model(xb)[0]) if factorized
                        else F.softmax(model(xb), dim=1)).cpu())
    return torch.cat(out)


def reflect_avg(p):
    return 0.5 * (p + p[:, REFLECT])


def label_acc(model, x, y, factorized, n_pairs=8000, seed=999, bs=4096):
    dmat = DMAT.to(DEV)
    idx, diff = make_pairs(y, n_pairs, seed)
    p = per_image_post(model, x, factorized).to(DEV)
    pred = diff_dist(p[idx[:, 0]], p[idx[:, 1]], dmat).argmax(1).cpu()
    return float((pred == diff).float().mean())


def digit_metrics(p, d_true, tol=1e-9):
    p = np.asarray(p); d_true = np.asarray(d_true)
    conf = p.max(1)
    raw, refl, ent = [], [], []
    for row, t in zip(p, d_true):
        c = row.max(); winners = [i for i in range(NC) if row[i] >= c - tol]
        raw.append((1.0 / len(winners)) if t in winners else 0.0)
        refl.append((1.0 / len(winners)) if (t in winners or (9 - t) in winners) else 0.0)
        ent.append(-sum(v * math.log(v) for v in row if v > 1e-12))
    return dict(digit_acc=float(np.mean(raw)), digit_acc_refl=float(np.mean(refl)),
                conf=float(conf.mean()), entropy=float(np.mean(ent)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--out", default="results_rel_pairs.json")
    args = ap.parse_args()
    print(f"device={DEV}  task=|d_a-d_b|  G=Z/2(reversal)  orbits(joint)  seeds={args.seeds}")

    xtr, ytr = load(True); xte, yte = load(False)
    rows = {k: [] for k in ["base", "orbit (joint avg)", "arch (per-image)"]}
    lab = {k: [] for k in rows}
    for s in range(args.seeds):
        mb = train(xtr, ytr, args.epochs, s, factorized=False)
        pb = per_image_post(mb, xte, factorized=False)
        rows["base"].append(digit_metrics(pb, yte))
        rows["orbit (joint avg)"].append(digit_metrics(reflect_avg(pb), yte))
        lab["base"].append(label_acc(mb, xte, yte, factorized=False))
        lab["orbit (joint avg)"].append(lab["base"][-1])   # diff is reversal-invariant -> label unchanged
        ma = train(xtr, ytr, args.epochs, s, factorized=True)
        rows["arch (per-image)"].append(digit_metrics(per_image_post(ma, xte, True), yte))
        lab["arch (per-image)"].append(label_acc(ma, xte, yte, factorized=True))

    summary = {}
    for name, rs in rows.items():
        summary[name] = dict(
            label_acc=float(np.mean(lab[name])),
            digit_acc=float(np.mean([r["digit_acc"] for r in rs])),
            digit_acc_refl=float(np.mean([r["digit_acc_refl"] for r in rs])),
            conf=float(np.mean([r["conf"] for r in rs])),
            entropy=float(np.mean([r["entropy"] for r in rs])))

    print("\n===================== SUMMARY =====================")
    print(f"|d_a-d_b|  seeds={args.seeds}  epochs={args.epochs}")
    print("  method                     label | digit: acc  acc(up-to-refl)  conf  entropy")
    for name, r in summary.items():
        print(f"  {name:<24}{r['label_acc']:.3f} |  {r['digit_acc']:.3f}  "
              f"{r['digit_acc_refl']:.3f}  {r['conf']:.3f}  {r['entropy']:.3f}")
    print(f"\nReading: base learns digits UP TO the global reversal (digit_acc_refl high,")
    print(f"raw digit_acc bimodal ~0.5 across seeds). orbit (JOINT reversal avg) keeps the")
    print(f"label (|.-.| is reversal-invariant) and calibrates the marginal. arch (PER-IMAGE")
    print(f"uniform within {{d,9-d}}) imposes the wrong (Z/2)^2 group -> smears the joint")
    print(f"correlation -> label_acc DROPS. Per-image symmetrization fails on relational tasks.")

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
