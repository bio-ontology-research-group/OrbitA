"""
Part A of the scale study: parity-of-sum = (sum of n MNIST digits) mod 2.

A single bit depending on all n digits (non-decomposable), symmetric (S_5 x S_5 on values:
evens/odds interchangeable -> reasoning shortcut), non-trivial at every n. We compare the
COST and the LEARNING of two exact WMC engines as n grows:

  naive ground WMC : enumerate all 10^n value-tuples            -> O(10^n), hits a wall
  lifted-exact     : 2-state DP over the running sum-parity     -> O(n), scales

(Real NeSyDM = sampling is run separately; expected to fail as n grows, XOR-like.)

We TRAIN the perceptor with the lifted engine (exact gradient) and report label-acc + ECE;
we MEASURE the forward WMC time of naive vs lifted on a fixed batch to show the cost wall.

Run: uv run parity_scale.py --epochs 6 --seeds 2
"""

import argparse, itertools as it, json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

MNIST_ROOT = os.environ.get("MNIST_ROOT", os.path.expanduser("~/.cache/hott-nesy/mnist"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NC = 10
EVEN = [0, 2, 4, 6, 8]; ODD = [1, 3, 5, 7, 9]
NS = [2, 4, 6, 8, 10, 12]
NAIVE_MAX_TUPLES = 2_000_000            # above this, naive ground WMC is marked infeasible


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1); self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64); self.head = nn.Linear(64, NC)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2); x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return self.head(F.relu(self.fc1(x.flatten(1))))


def load(train):
    ds = datasets.MNIST(MNIST_ROOT, train=train, download=True)
    x = ((ds.data.float() / 255.0 - 0.1307) / 0.3081).unsqueeze(1)
    return x, ds.targets.long()


def make_sets(y, n, n_sets, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(y), (n_sets, n), generator=g)
    parity = (y[idx].sum(1) % 2)                              # 0 even, 1 odd
    return idx, parity


def probs(model, imgs):
    B, n = imgs.shape[:2]
    return F.softmax(model(imgs.reshape(B * n, 1, 28, 28)), 1).reshape(B, n, NC)


def lifted_p_odd(p):
    """P(sum is odd) via 2-state parity DP. p:[B,n,10] -> [B]. O(n)."""
    pe = p[:, :, EVEN].sum(-1); po = p[:, :, ODD].sum(-1)     # [B,n]
    e = torch.ones(p.shape[0], device=p.device); o = torch.zeros_like(e)
    for i in range(p.shape[1]):
        e, o = e * pe[:, i] + o * po[:, i], e * po[:, i] + o * pe[:, i]
    return o


def naive_p_odd(p):
    """Ground WMC: enumerate all 10^n tuples, sum probability of odd-sum ones. O(10^n)."""
    B, n, _ = p.shape
    tuples = torch.tensor(list(it.product(range(NC), repeat=n)), device=p.device)  # [10^n, n]
    odd = (tuples.sum(1) % 2 == 1)                            # [10^n]
    prod = torch.ones(B, tuples.shape[0], device=p.device)
    for k in range(n):
        prod = prod * p[:, k][:, tuples[:, k]]
    return prod[:, odd].sum(1)


def ece(conf, correct, n_bins=15):
    edges = torch.linspace(0, 1, n_bins + 1); e = 0.0
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.any():
            e += m.float().mean() * (conf[m].mean() - correct[m].float().mean()).abs()
    return float(e)


def train(x, y, n, epochs, seed, n_sets=30000, lr=1e-3, bs=256):
    set_seed(seed); model = CNN().to(DEV); opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx, par = make_sets(y, n, n_sets, seed)
    for _ in range(epochs):
        model.train(); perm = torch.randperm(n_sets)
        for i in range(0, n_sets, bs):
            b = perm[i:i + bs]
            po = lifted_p_odd(probs(model, x[idx[b]].to(DEV))).clamp(1e-6, 1 - 1e-6)
            loss = F.binary_cross_entropy(po, par[b].float().to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); return model


@torch.no_grad()
def evaluate(model, x, y, n, n_sets=10000, seed=999, bs=2048):
    idx, par = make_sets(y, n, n_sets, seed); P = []
    for i in range(0, n_sets, bs):
        P.append(lifted_p_odd(probs(model, x[idx[i:i + bs]].to(DEV))).cpu())
    P = torch.cat(P); pred = (P > 0.5).long()
    conf = torch.where(P > 0.5, P, 1 - P)
    return dict(label_acc=float((pred == par).float().mean()), ece=ece(conf, pred == par))


@torch.no_grad()
def wmc_times(model, x, y, n, bs=64):
    """Forward WMC wall-clock: lifted (always) vs naive (if feasible)."""
    idx, _ = make_sets(y, n, bs, 0); p = probs(model, x[idx].to(DEV))
    if DEV == "cuda": torch.cuda.synchronize()
    t0 = time.time(); lifted_p_odd(p); (torch.cuda.synchronize() if DEV == "cuda" else None)
    lt = (time.time() - t0) / bs
    if NC ** n <= NAIVE_MAX_TUPLES:
        try:
            if DEV == "cuda": torch.cuda.synchronize()
            t0 = time.time(); naive_p_odd(p); (torch.cuda.synchronize() if DEV == "cuda" else None)
            nt = (time.time() - t0) / bs
        except RuntimeError:
            nt = None
    else:
        nt = None
    return lt, nt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="results_parity_scale.json")
    args = ap.parse_args()
    print(f"device={DEV}  parity-of-sum scale study  seeds={args.seeds} epochs={args.epochs}")
    xtr, ytr = load(True); xte, yte = load(False)

    print("\n  n | lifted: label-acc  ECE | WMC time/ex: lifted    naive       naive #tuples")
    summ = {}
    for n in NS:
        rs = [evaluate(m, xte, yte, n) for m in
              [train(xtr, ytr, n, args.epochs, s) for s in range(args.seeds)]]
        acc = float(np.mean([r["label_acc"] for r in rs])); ec = float(np.mean([r["ece"] for r in rs]))
        m0 = train(xtr, ytr, n, 1, 0)
        lt, nt = wmc_times(m0, xtr, ytr, n)
        naive_str = f"{nt*1e3:.3f} ms" if nt is not None else "INFEASIBLE"
        print(f"  {n:>2}| {acc:.3f}          {ec:.3f} | {lt*1e3:8.3f} ms  {naive_str:>11}  10^{n}={NC**n:.0e}")
        summ[f"n{n}"] = dict(label_acc=acc, ece=ec, lifted_ms=lt * 1e3,
                             naive_ms=(nt * 1e3 if nt is not None else None), tuples=NC ** n)

    print("\nReading: lifted trains + evaluates at every n at O(n) cost; naive ground WMC cost")
    print("grows as 10^n and becomes INFEASIBLE. (NeSyDM sampling run separately: expect it to")
    print("learn small n but fail as n grows -- parity is XOR-like.)")
    with open(args.out, "w") as f:
        json.dump(summ, f, indent=2)


if __name__ == "__main__":
    main()
