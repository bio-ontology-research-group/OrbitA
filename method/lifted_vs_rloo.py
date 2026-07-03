"""
Three ways to compute the SAME WMC for "sum of n MNIST digits = y", inside one NeSy loop:

  flat-exact   : sum over all V^n ordered tuples (reference; exact but O(V^n)).
  lifted-exact : convolution DP over the sum-distribution, O(n*V*9n). Exact, cheap. <- OURS
                 (the count-state IS the orbit under object-permutation S_n; this is the
                 homotopy-cardinality circuit made computational.)
  rloo         : NeSyDM-style sampling + REINFORCE-leave-one-out gradient (approximate).

flat-exact and lifted-exact give the IDENTICAL value/gradient (lifted is just the cheap way);
we verify that, then compare lifted-exact vs rloo as the SET SIZE n grows. Claim: rloo's
gradient is noisy and degrades with n (sparse constraint satisfaction), while lifted-exact
stays exact and cheap -> better concept accuracy + calibration, especially at large n.

Metrics (all per-image digit): concept-acc [0,1] higher better; ECE [0,1] lower better;
label-acc [0,1] higher better. grad-std = noise of the gradient estimate (lower better; 0 for exact).

Run: uv run lifted_vs_rloo.py --seeds 2 --epochs 5 --S 64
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
from torch.distributions import Categorical
from torchvision import datasets

MNIST_ROOT = os.environ.get("MNIST_ROOT", os.path.expanduser("~/.cache/hott-nesy/mnist"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NC = 10
SIZES = [2, 3, 4, 5]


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
    return x, ds.targets.long()


def make_sets(y, n, n_sets, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(y), (n_sets, n), generator=g)
    s = y[idx].sum(1)
    return idx, s


# ---- the three WMC implementations of P(sum = label) ----
def sum_dist(p):
    """lifted: convolution over the sum. p:[B,n,NC] -> dist over 0..9n, [B, 9n+1]. Exact, O(n*V*9n)."""
    B, n, _ = p.shape
    dist = p[:, 0]
    for i in range(1, n):
        L = dist.shape[1]
        nd = dist.new_zeros(B, L + NC - 1)
        pi = p[:, i]
        for d in range(NC):
            nd[:, d:d + L] = nd[:, d:d + L] + dist * pi[:, d:d + 1]
        dist = nd
    return dist


def lifted_logp(p, label):
    d = sum_dist(p)
    return d.gather(1, label[:, None]).squeeze(1).clamp_min(1e-12).log()


def flat_logp(p, label):
    """flat: brute sum over all V^n tuples (reference, O(V^n); only call for small n)."""
    B, n, _ = p.shape
    tuples = torch.tensor(list(it.product(range(NC), repeat=n)), device=p.device)  # [T,n]
    sums = tuples.sum(1)                                                            # [T]
    prod = torch.ones(B, tuples.shape[0], device=p.device)
    for k in range(n):
        prod = prod * p[:, k][:, tuples[:, k]]
    out = torch.zeros(B, int(sums.max()) + 1, device=p.device)
    out.index_add_(1, sums, prod)
    return out.gather(1, label[:, None]).squeeze(1).clamp_min(1e-12).log()


def rloo_loss(p, label, S):
    """NeSyDM-style: sample S tuples, reward=1[sum==y], REINFORCE leave-one-out gradient."""
    dist = Categorical(probs=p)                       # batched over [B,n]
    samp = dist.sample((S,))                          # [S,B,n]
    reward = (samp.sum(-1) == label[None]).float()    # [S,B]
    logp = dist.log_prob(samp).sum(-1)                # [S,B]
    total = reward.sum(0, keepdim=True)
    baseline = (total - reward) / max(S - 1, 1)       # leave-one-out
    adv = (reward - baseline).detach()
    return -(adv * logp).mean(), float(reward.mean())  # loss, estimated P(sat)


def probs(model, imgs):
    B, n = imgs.shape[:2]
    return F.softmax(model(imgs.reshape(B * n, 1, 28, 28)), 1).reshape(B, n, NC)


def train(x, y, n, epochs, seed, method, S, n_sets=20000, lr=1e-3, bs=128):
    set_seed(seed)
    model = CNN().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx, lab = make_sets(y, n, n_sets, seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_sets)
        for i in range(0, n_sets, bs):
            b = perm[i:i + bs]
            p = probs(model, x[idx[b]].to(DEV)); lb = lab[b].to(DEV)
            if method == "lifted":
                loss = -lifted_logp(p, lb).mean()
            else:
                loss, _ = rloo_loss(p, lb, S)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def ece(conf, correct, n_bins=15):
    edges = torch.linspace(0, 1, n_bins + 1); e = 0.0
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.any():
            e += m.float().mean() * (conf[m].mean() - correct[m].float().mean()).abs()
    return float(e)


@torch.no_grad()
def evaluate(model, x, y, n, n_sets=8000, seed=999, bs=2048):
    idx, lab = make_sets(y, n, n_sets, seed)
    digit_ok, conf_all, sum_ok = [], [], []
    for i in range(0, n_sets, bs):
        ii = idx[i:i + bs]
        p = probs(model, x[ii].to(DEV)).cpu()
        true = y[ii]                                    # [B,n]
        pred = p.argmax(-1)
        digit_ok.append((pred == true).flatten())
        conf_all.append(p.max(-1).values.flatten())
        sum_ok.append(pred.sum(1) == lab[i:i + bs])
    digit_ok = torch.cat(digit_ok); conf = torch.cat(conf_all); sum_ok = torch.cat(sum_ok)
    return dict(concept_acc=float(digit_ok.float().mean()),
                ece=ece(conf, digit_ok),
                label_acc=float(sum_ok.float().mean()))


@torch.no_grad()
def grad_std_probe(model, x, y, n, method, S, seed=7, K=10):
    """Noise of the gradient estimate on a FIXED batch (recomputed K times). 0 for exact."""
    idx, lab = make_sets(y, n, 128, seed)
    imgs = x[idx].to(DEV); lb = lab.to(DEV)
    grads = []
    for _ in range(K):
        with torch.enable_grad():
            p = probs(model, imgs)
            if method == "lifted":
                loss = -lifted_logp(p, lb).mean()
            else:
                loss, _ = rloo_loss(p, lb, S)
            g = torch.autograd.grad(loss, model.head.weight)[0].flatten()
        grads.append(g)
    G = torch.stack(grads)
    return float(G.std(0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--S", type=int, default=64, help="rloo samples")
    ap.add_argument("--out", default="results_lifted_vs_rloo.json")
    args = ap.parse_args()
    print(f"device={DEV}  sum-of-n MNIST  S(rloo)={args.S}  seeds={args.seeds} epochs={args.epochs}")

    xtr, ytr = load(True); xte, yte = load(False)

    # correctness check: flat == lifted at n=3
    set_seed(0); m = CNN().to(DEV)
    idx, lab = make_sets(ytr, 3, 256, 0)
    p = probs(m, xtr[idx].to(DEV))
    diff = (flat_logp(p, lab.to(DEV)) - lifted_logp(p, lab.to(DEV))).abs().max().item()
    print(f"flat vs lifted max|logP diff| at n=3: {diff:.2e}  (should be ~0)\n")

    summary = {}
    print("  n | method   | concept-acc  ECE     label-acc | grad-std | flat-ops  lifted-ops")
    for n in SIZES:
        flat_ops = NC ** n
        lifted_ops = n * NC * (9 * n + 1)
        for method in ("lifted", "rloo"):
            accs = []
            for s in range(args.seeds):
                mdl = train(xtr, ytr, n, args.epochs, s, method, args.S)
                accs.append(evaluate(mdl, xte, yte, n))
            gstd = grad_std_probe(train(xtr, ytr, n, 1, 0, method, args.S), xtr, ytr, n, method, args.S)
            r = {k: float(np.mean([a[k] for a in accs])) for k in accs[0]}
            summary[f"n{n}_{method}"] = {**r, "grad_std": gstd, "flat_ops": flat_ops, "lifted_ops": lifted_ops}
            print(f"  {n} | {method:<8} | {r['concept_acc']:.3f}        {r['ece']:.3f}   "
                  f"{r['label_acc']:.3f}     | {gstd:.2e} | {flat_ops:<9} {lifted_ops}")

    print("\nReading: lifted-exact == flat-exact in value (diff ~0) but vastly cheaper (lifted-ops <<")
    print("flat-ops as n grows). vs rloo: lifted has zero gradient noise; if rloo's concept-acc/ECE")
    print("degrade relative to lifted as n grows, exact-cheap WMC beats sampling where NeSyDM must sample.")
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
