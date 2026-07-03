"""
Multi-task pair tasks: does a SECOND relational task make the latent digit identifiable,
and does that improve concept accuracy? And in the single-task (unidentifiable) regime,
do RS-aware methods calibrate the residual without breaking the label?

Two MNIST images, latent digits d_a, d_b in {0..9}. Two symbolic labels on the SAME pair:
  A:  |d_a - d_b|         -> symmetry G_A = {id, d->9-d}     (reversal)
  B:  (d_a + d_b) mod 10  -> symmetry G_B = {id, d->d+5}     (since (a+5)+(b+5)=a+b mod 10)

G_A n G_B = {id}: each task alone is 2-fold ambiguous (different involutions), both together
identify the digit. Regimes: single-A, single-B, multi (A+B).

Methods:
  base       shared CNN + softmax perceptor, circuit NLL.
  orbit-avg  base + INFERENCE-time symmetrization of the marginal over the task group
             (inert on the label; calibrates the marginal). Control.
  arch       factorized perceptor, forced uniform within each task orbit {d, g.d}
             (per-image baking -> the WRONG (Z/2)^2 group -> should smear the label).
  BEARS      diversity-trained ensemble of K perceptors (KL from running mean + entropy).
  NeSyDM     (staged separately).

Run: uv run multitask_pairs.py --seeds 3 --epochs 15 --bears_k 3 --out results_multitask.json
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
REV = [9 - d for d in range(NC)]
SH5 = [(d + 5) % NC for d in range(NC)]
ORBITS_A = [[0, 9], [1, 8], [2, 7], [3, 6], [4, 5]]      # {d, 9-d}
ORBITS_B = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]      # {d, d+5}

AMAT = torch.zeros(NC, NC, NC)
BMAT = torch.zeros(NC, NC, NC)
for _i in range(NC):
    for _j in range(NC):
        AMAT[abs(_i - _j), _i, _j] = 1.0
        BMAT[(_i + _j) % NC, _i, _j] = 1.0


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.head = nn.Linear(64, NC)

    def feats(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return F.relu(self.fc1(x.flatten(1)))

    def forward(self, x):
        return self.head(self.feats(x))


class FactCNN(CNN):
    """Factorized perceptor: orbit logit (which {d,g.d} pair) + within-orbit logit."""
    def __init__(self):
        super().__init__()
        self.orbit_head = nn.Linear(64, 5)
        self.within_head = nn.Linear(64, NC)

    def prob(self, x, orbits, uniform_within):
        e = self.feats(x)
        pi = F.softmax(self.orbit_head(e), 1)              # [B,5]
        wl = self.within_head(e)
        p = e.new_zeros(e.shape[0], NC)
        for oi, (a, b) in enumerate(orbits):
            if uniform_within:
                wa = wb = 0.5
            else:
                w = F.softmax(torch.stack([wl[:, a], wl[:, b]], 1), 1)
                wa, wb = w[:, 0], w[:, 1]
            p[:, a] = pi[:, oi] * wa
            p[:, b] = pi[:, oi] * wb
        return p


def circuit(pa, pb, mat):
    return torch.einsum('ni,kij,nj->nk', pa, mat, pb)


def mats_for(regime):
    m = []
    if regime in ("A", "AB"):
        m.append(("A", AMAT))
    if regime in ("B", "AB"):
        m.append(("B", BMAT))
    return m


def load(train):
    ds = datasets.MNIST(MNIST_ROOT, train=train, download=True)
    x = ((ds.data.float() / 255.0 - 0.1307) / 0.3081).unsqueeze(1)
    return x, ds.targets.long()


def make_pairs(y, n_pairs, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(y), (n_pairs, 2), generator=g)
    da, db = y[idx[:, 0]], y[idx[:, 1]]
    return idx, {"A": (da - db).abs(), "B": (da + db) % NC}


def p_from(model, xb, regime, method):
    if method == "arch":
        orbits = ORBITS_A if regime == "A" else ORBITS_B
        return model.prob(xb, orbits, uniform_within=True)
    return F.softmax(model(xb), 1)


def train(x, y, epochs, seed, regime, method, prev_models=None,
          g1=2.0, g2=0.5, lr=1e-3, bs=256, n_pairs=30000):
    set_seed(seed)
    model = (FactCNN() if method == "arch" else CNN()).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mats = [(n, m.to(DEV)) for n, m in mats_for(regime)]
    idx, labs = make_pairs(y, n_pairs, seed)
    nP = idx.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(nP)
        for i in range(0, nP, bs):
            b = perm[i:i + bs]
            xa, xb = x[idx[b, 0]].to(DEV), x[idx[b, 1]].to(DEV)
            pa, pb = p_from(model, xa, regime, method), p_from(model, xb, regime, method)
            loss = 0.0
            for nm, mat in mats:
                loss = loss + F.nll_loss(torch.log(circuit(pa, pb, mat).clamp_min(1e-8)),
                                         labs[nm][b].to(DEV))
            if prev_models:                                # BEARS diversity on the perceptor
                with torch.no_grad():
                    pbar = torch.zeros_like(pa)
                    for m in prev_models:
                        pbar += F.softmax(m(xa), 1)
                    pbar = (pbar / len(prev_models)).clamp_min(1e-6)
                kl = (pa * (torch.log(pa.clamp_min(1e-7)) - torch.log(pbar))).sum(1).mean()
                ent = -(pa * torch.log(pa.clamp_min(1e-7))).sum(1).mean()
                loss = loss - g1 * kl - g2 * ent
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


@torch.no_grad()
def post(model, x, regime, method, symmetrize=None, bs=4096):
    out = []
    for i in range(0, len(x), bs):
        p = p_from(model, x[i:i + bs].to(DEV), regime, method)
        if symmetrize == "A":
            p = 0.5 * (p + p[:, REV])
        elif symmetrize == "B":
            p = 0.5 * (p + p[:, SH5])
        out.append(p.cpu())
    return torch.cat(out)


def digit_metrics(p, y):
    from scipy.optimize import linear_sum_assignment
    pred = p.argmax(1).numpy(); true = y.numpy()
    raw = float((pred == true).mean())
    upA = float(((pred == true) | (pred == np.array(REV)[true])).mean())
    upB = float(((pred == true) | (pred == np.array(SH5)[true])).mean())
    cm = np.zeros((NC, NC))
    for pr, tr in zip(pred, true):
        cm[pr, tr] += 1
    ri, ci = linear_sum_assignment(-cm)
    remap = {int(r): int(c) for r, c in zip(ri, ci)}
    perm = float((np.array([remap[q] for q in pred]) == true).mean())
    ent = float(np.mean([-sum(v * math.log(v) for v in row if v > 1e-12) for row in p.numpy()]))
    conf = float(p.max(1).values.mean())
    return dict(raw=raw, upA=upA, upB=upB, perm=perm, entropy=ent, conf=conf)


@torch.no_grad()
def label_acc(models, x, y, regime, method, symmetrize=None, n_pairs=8000, seed=999):
    idx, labs = make_pairs(y, n_pairs, seed)
    ps = torch.stack([post(m, x, regime, method, symmetrize) for m in models]).mean(0)
    accs = {}
    for nm, mat in mats_for(regime):
        pred = circuit(ps[idx[:, 0]].to(DEV), ps[idx[:, 1]].to(DEV), mat.to(DEV)).argmax(1).cpu()
        accs[nm] = float((pred == labs[nm]).float().mean())
    return accs, ps[torch.arange(len(x))] if False else None


def run_cell(xtr, ytr, xte, yte, regime, method, seeds, epochs, bears_k):
    """Return averaged digit metrics + label accuracies for a (regime, method) cell."""
    ms, labaccs = [], []
    for s in range(seeds):
        if method == "BEARS":
            models, prev = [], []
            for t in range(bears_k):
                m = train(xtr, ytr, epochs, 100 + t + 10 * s, regime, "base",
                          prev_models=prev if t > 0 else None)
                models.append(m); prev = models
            p = torch.stack([post(m, xte, regime, "base") for m in models]).mean(0)
            la, _ = label_acc(models, xte, yte, regime, "base")
        else:
            sym = {"orbit-avg": ("A" if regime == "A" else "B")}.get(method)
            base_method = "arch" if method == "arch" else "base"
            m = train(xtr, ytr, epochs, s, regime, base_method)
            # digit/calibration readout uses the symmetrized marginal; the LABEL uses the
            # raw joint belief (joint orbit-averaging is provably label-preserving, so
            # orbit-avg's label == base's label -- symmetrizing marginals independently
            # would wrongly impose (Z/2)^2 and smear it).
            p = post(m, xte, regime, base_method, symmetrize=sym)
            la, _ = label_acc([m], xte, yte, regime, base_method, symmetrize=None)
        ms.append(digit_metrics(p, yte)); labaccs.append(la)
    out = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    out["raw_std"] = float(np.std([m["raw"] for m in ms]))
    for nm in labaccs[0]:
        out[f"label_{nm}"] = float(np.mean([la[nm] for la in labaccs]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bears_k", type=int, default=3)
    ap.add_argument("--out", default="results_multitask.json")
    args = ap.parse_args()
    print(f"device={DEV}  multitask pairs  A=|a-b|(G=rev)  B=(a+b)%10(G=+5)  GA n GB={{id}}")
    print(f"chance digit=0.10  ln2={math.log(2):.2f}  ln10={math.log(10):.2f}  "
          f"seeds={args.seeds} epochs={args.epochs} bears_k={args.bears_k}")

    xtr, ytr = load(True); xte, yte = load(False)
    cells = [("single-A", "base"), ("single-A", "orbit-avg"), ("single-A", "arch"),
             ("single-A", "BEARS"),
             ("single-B", "base"),
             ("multi (A+B)", "base"), ("multi (A+B)", "BEARS")]
    reg_map = {"single-A": "A", "single-B": "B", "multi (A+B)": "AB"}

    summary = {}
    for rname, method in cells:
        key = f"{rname} / {method}"
        summary[key] = run_cell(xtr, ytr, xte, yte, reg_map[rname], method,
                                args.seeds, args.epochs, args.bears_k)

    print("\n===================== SUMMARY =====================")
    print("  regime / method            digit raw(std) up-perm  entropy  conf | label_A label_B")
    for key, r in summary.items():
        la = f"{r.get('label_A', float('nan')):.3f}"
        lb = f"{r.get('label_B', float('nan')):.3f}" if "label_B" in r else "  -  "
        print(f"  {key:<26} {r['raw']:.3f}({r['raw_std']:.2f}) {r['perm']:.3f}   "
              f"{r['entropy']:.3f}    {r['conf']:.3f} | {la}   {lb}")
    print("\nReading: single-A base commits (entropy~0, raw bimodal) but solves label_A; orbit-avg")
    print("raises entropy toward ln2 keeping label_A (calibration, inert); arch (per-image baking)")
    print("smears label_A (wrong (Z/2)^2 group); BEARS calibrates via diversity. multi base pins")
    print("the TRUE digit (raw->~1, std->0) -- accuracy from identifiability, not symmetrization.")

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
