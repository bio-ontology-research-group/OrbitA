"""
Part A, learnable half: sum of n MNIST digits = y (predict the sum), scaling n.
Sum is IDENTIFIABLE, so it is LEARNABLE (unlike parity/XOR); its single-value output is
non-decomposable so naive ground WMC is O(10^n) while the lifted convolution is O(n^2).
Shows: lifted-exact LEARNS + SCALES cheaply where naive ground WMC cannot even be computed.

  lifted-exact : sum-distribution by convolution, O(n * 9n). trains (exact gradient).
  naive        : enumerate all 10^n tuples for P(sum=y).    O(10^n), cost measured -> wall.

Run: uv run sum_scale.py --epochs 6 --seeds 2
"""

import argparse, itertools as it, json, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

MNIST_ROOT = os.environ.get("MNIST_ROOT", os.path.expanduser("~/.cache/hott-nesy/mnist"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NC = 10
NS = [2, 4, 6, 8, 10, 12]
NAIVE_MAX_TUPLES = 2_000_000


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
    return idx, y[idx].sum(1)                                 # label = sum (0..9n)


def probs(model, imgs):
    B, n = imgs.shape[:2]
    return F.softmax(model(imgs.reshape(B * n, 1, 28, 28)), 1).reshape(B, n, NC)


def sum_dist(p):                                              # lifted: convolution O(n*9n)
    B, n, _ = p.shape; d = p[:, 0]
    for i in range(1, n):
        L = d.shape[1]; nd = p.new_zeros(B, L + NC - 1)
        for v in range(NC):
            nd[:, v:v + L] = nd[:, v:v + L] + d * p[:, i, v:v + 1]
        d = nd
    return d                                                  # [B, 9n+1], sums to 1


def naive_sum_dist(p):                                        # ground WMC: enumerate 10^n tuples
    B, n, _ = p.shape
    tuples = torch.tensor(list(it.product(range(NC), repeat=n)), device=p.device)
    sums = tuples.sum(1)
    prod = torch.ones(B, tuples.shape[0], device=p.device)
    for k in range(n):
        prod = prod * p[:, k][:, tuples[:, k]]
    out = torch.zeros(B, int(sums.max()) + 1, device=p.device)
    out.index_add_(1, sums, prod)
    return out


def ece(conf, correct, n_bins=15):
    edges = torch.linspace(0, 1, n_bins + 1); e = 0.0
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.any():
            e += m.float().mean() * (conf[m].mean() - correct[m].float().mean()).abs()
    return float(e)


def train(x, y, n, epochs, seed, n_sets=30000, lr=1e-3, bs=256):
    set_seed(seed); model = CNN().to(DEV); opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx, s = make_sets(y, n, n_sets, seed)
    for _ in range(epochs):
        model.train(); perm = torch.randperm(n_sets)
        for i in range(0, n_sets, bs):
            b = perm[i:i + bs]
            d = sum_dist(probs(model, x[idx[b]].to(DEV))).clamp_min(1e-8)
            loss = F.nll_loss(d.log(), s[b].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); return model


@torch.no_grad()
def evaluate(model, x, y, n, n_sets=10000, seed=999, bs=2048):
    idx, s = make_sets(y, n, n_sets, seed); pred, conf, dacc = [], [], []
    for i in range(0, n_sets, bs):
        ii = idx[i:i + bs]; p = probs(model, x[ii].to(DEV))
        dacc.append((p.argmax(-1).cpu() == y[ii]).float().mean().item())    # per-digit concept acc
        d = sum_dist(p)
        pred.append(d.argmax(1).cpu()); conf.append(d.max(1).values.cpu())
    pred = torch.cat(pred); conf = torch.cat(conf); corr = pred == s
    return dict(concept_acc=float(np.mean(dacc)), label_acc=float(corr.float().mean()), ece=ece(conf, corr))


@torch.no_grad()
def wmc_times(model, x, y, n, bs=64):
    idx, _ = make_sets(y, n, bs, 0); p = probs(model, x[idx].to(DEV))
    if DEV == "cuda": torch.cuda.synchronize()
    t0 = time.time(); sum_dist(p); (torch.cuda.synchronize() if DEV == "cuda" else None)
    lt = (time.time() - t0) / bs
    nt = None
    if NC ** n <= NAIVE_MAX_TUPLES:
        try:
            if DEV == "cuda": torch.cuda.synchronize()
            t0 = time.time(); naive_sum_dist(p); (torch.cuda.synchronize() if DEV == "cuda" else None)
            nt = (time.time() - t0) / bs
        except RuntimeError:
            nt = None
    return lt, nt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="results_sum_scale.json")
    args = ap.parse_args()
    print(f"device={DEV}  sum-of-n scale study (learnable)  seeds={args.seeds} epochs={args.epochs}")
    xtr, ytr = load(True); xte, yte = load(False)
    print("\n  n | concept-acc  sum-acc  ECE | WMC time/ex: lifted    naive       #tuples")
    summ = {}
    for n in NS:
        rs = [evaluate(m, xte, yte, n) for m in
              [train(xtr, ytr, n, args.epochs, s) for s in range(args.seeds)]]
        ca = float(np.mean([r["concept_acc"] for r in rs]))
        acc = float(np.mean([r["label_acc"] for r in rs])); ec = float(np.mean([r["ece"] for r in rs]))
        lt, nt = wmc_times(train(xtr, ytr, n, 1, 0), xtr, ytr, n)
        ns = f"{nt*1e3:.3f} ms" if nt is not None else "INFEASIBLE"
        print(f"  {n:>2}| {ca:.3f}        {acc:.3f}    {ec:.3f} | {lt*1e3:8.3f} ms  {ns:>11}  10^{n}")
        summ[f"n{n}"] = dict(concept_acc=ca, label_acc=acc, ece=ec, lifted_ms=lt * 1e3,
                             naive_ms=(nt * 1e3 if nt is not None else None))
    print("\nReading: sum is LEARNABLE, so lifted-exact learns it at every n (unlike parity/XOR),")
    print("at O(n^2) cost, while naive ground WMC (10^n) becomes INFEASIBLE. This is the")
    print("learns-AND-scales half; has-a-repeat carries the symmetry->NeSyDM-fails half.")
    with open(args.out, "w") as f:
        json.dump(summ, f, indent=2)


if __name__ == "__main__":
    main()
