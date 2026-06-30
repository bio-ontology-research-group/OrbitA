"""
Trainable version of the multiset-WMC bias: does training a perceptor with FLAT WMC
(NeSyDM's L_y) bias it toward all-distinct, and does the |Aut| (groupoid) correction fix it?

Task: a SET of n=3 MNIST images; the latent is the MULTISET of digits. Data is generated
UNIFORMLY over multisets (up-to-iso). A shared CNN gives a per-image digit distribution p_i.
The multiset likelihood is
    flat(M)      = sum over DISTINCT tuples of M of prod_i p_i(.)      (a proper dist: sum_M flat=1)
    corrected(M) = flat(M) * |Aut(M)| / Z                              (groupoid / up-to-iso)
We TRAIN one model with -log flat(M_true) and one with -log corrected(M_true), then report
multiset-recovery accuracy split by whether the true multiset has a repeat.

Claim: flat under-recovers has-repeat examples and over-predicts all-distinct; corrected fixes it.

Run: uv run multiset_train.py --seeds 3 --epochs 8 --out results_multiset_train.json
"""

import argparse
import itertools as it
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
N = 3

# enumerate tuples and multisets
TUPLES = list(it.product(range(NC), repeat=N))                 # 1000
MULTISETS = list(it.combinations_with_replacement(range(NC), N))  # 220
MS_ID = {m: i for i, m in enumerate(MULTISETS)}
NM = len(MULTISETS)


def aut(m):
    p = 1
    for v in set(m):
        p *= math.factorial(m.count(v))
    return p


AUT = torch.tensor([float(aut(m)) for m in MULTISETS])         # [NM]
HASREP = torch.tensor([len(set(m)) < N for m in MULTISETS])    # [NM] bool
T0 = torch.tensor([t[0] for t in TUPLES])
T1 = torch.tensor([t[1] for t in TUPLES])
T2 = torch.tensor([t[2] for t in TUPLES])
TUP_MS = torch.tensor([MS_ID[tuple(sorted(t))] for t in TUPLES])  # [1000] -> multiset id


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.head = nn.Linear(64, NC)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return self.head(F.relu(self.fc1(x.flatten(1))))


def load(train):
    ds = datasets.MNIST(MNIST_ROOT, train=train, download=True)
    x = ((ds.data.float() / 255.0 - 0.1307) / 0.3081).unsqueeze(1)
    by_digit = [(ds.targets == d).nonzero().flatten() for d in range(NC)]
    return x, by_digit


def make_sets(by_digit, n_sets, seed):
    g = random.Random(seed)
    idx = torch.zeros(n_sets, N, dtype=torch.long)
    ms = torch.zeros(n_sets, dtype=torch.long)
    for j in range(n_sets):
        m = MULTISETS[g.randrange(NM)]          # UNIFORM over multisets
        digs = list(m); g.shuffle(digs)
        for k, d in enumerate(digs):
            pool = by_digit[d]
            idx[j, k] = pool[g.randrange(len(pool))]
        ms[j] = MS_ID[m]
    return idx, ms


def multiset_logprobs(model, imgs):
    """Return (log flat[B,NM], log corrected[B,NM]) from the 3 per-image distributions."""
    B = imgs.shape[0]
    p = F.softmax(model(imgs.reshape(B * N, 1, 28, 28)), 1).reshape(B, N, NC)
    p0, p1, p2 = p[:, 0], p[:, 1], p[:, 2]
    prod = p0[:, T0] * p1[:, T1] * p2[:, T2]                   # [B,1000]
    flat = torch.zeros(B, NM, device=imgs.device)
    flat.index_add_(1, TUP_MS.to(imgs.device), prod)          # [B,NM], sums to 1
    card = flat * AUT.to(imgs.device)
    card = card / card.sum(1, keepdim=True)
    return flat.clamp_min(1e-12).log(), card.clamp_min(1e-12).log()


def train(x, by_digit, epochs, seed, corrected, noise=0.0, n_sets=30000, lr=1e-3, bs=256):
    set_seed(seed)
    model = CNN().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx, ms = make_sets(by_digit, n_sets, seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_sets)
        for i in range(0, n_sets, bs):
            b = perm[i:i + bs]
            imgs = x[idx[b]].to(DEV); tgt = ms[b].to(DEV)
            if noise > 0:
                imgs = imgs + noise * torch.randn_like(imgs)   # induce perceptual ambiguity
            lf, lc = multiset_logprobs(model, imgs)
            ll = lc if corrected else lf
            loss = F.nll_loss(ll, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


@torch.no_grad()
def evaluate(model, x, by_digit, corrected, noise=0.0, n_sets=10000, seed=999, bs=2048):
    idx, ms = make_sets(by_digit, n_sets, seed)
    preds = []
    for i in range(0, n_sets, bs):
        imgs = x[idx[i:i + bs]].to(DEV)
        if noise > 0:
            imgs = imgs + noise * torch.randn_like(imgs)
        lf, lc = multiset_logprobs(model, imgs)
        preds.append((lc if corrected else lf).argmax(1).cpu())
    pred = torch.cat(preds)
    true_rep = HASREP[ms]; pred_rep = HASREP[pred]
    ok = pred == ms
    return dict(
        overall=float(ok.float().mean()),
        on_distinct=float(ok[~true_rep].float().mean()),
        on_repeat=float(ok[true_rep].float().mean()),
        pred_distinct_frac=float((~pred_rep).float().mean()),
        true_distinct_frac=float((~true_rep).float().mean()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--out", default="results_multiset_train.json")
    args = ap.parse_args()
    print(f"device={DEV}  trainable multiset WMC  n={N} V={NC}  {NM} multisets  "
          f"noise={args.noise}  seeds={args.seeds}")

    x, by_digit = load(True); xte, byte = load(False)
    res = {"flat WMC": [], "corrected (xAut)": []}
    for s in range(args.seeds):
        mf = train(x, by_digit, args.epochs, s, corrected=False, noise=args.noise)
        res["flat WMC"].append(evaluate(mf, xte, byte, corrected=False, noise=args.noise))
        mc = train(x, by_digit, args.epochs, s, corrected=True, noise=args.noise)
        res["corrected (xAut)"].append(evaluate(mc, xte, byte, corrected=True, noise=args.noise))

    summary = {k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} for k, v in res.items()}
    print("\n===================== SUMMARY =====================")
    print(f"trainable multiset recovery  n={N}  epochs={args.epochs}")
    print(f"  (true all-distinct frac = {summary['flat WMC']['true_distinct_frac']:.3f})")
    print("  method              overall   on all-distinct   on has-repeat   pred-all-distinct")
    for k, r in summary.items():
        print(f"  {k:<18}  {r['overall']:.3f}     {r['on_distinct']:.3f}           "
              f"{r['on_repeat']:.3f}          {r['pred_distinct_frac']:.3f}")
    print("\nReading: if flat WMC < corrected on has-repeat and over-predicts all-distinct, the")
    print("flat-WMC training bias is real and the |Aut| (groupoid) correction fixes it at LEARNING time.")

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
