"""
Lifted-exact WMC on "has a repeat" over n MNIST images -- the counterpart to the real
NeSyDM run (expressive/experiments/mnist_op/has_repeat.py). SAME task, SAME eval; the only
difference is TRAINING: here the label probability P(has-repeat) is computed EXACTLY by a
subset-count DP (the lifted circuit), giving exact gradients -- vs NeSyDM's sampled RLOO.

P(has repeat) = 1 - P(all distinct); P(all distinct) via subset-DP over the 10 values
(cost O(n * 2^10), exact, differentiable). Loss = BCE of the exact P against the label.

Metrics (identical to the NeSyDM run): concept-acc [0,1] up (chance ~0.1, digits are
unidentifiable here); label-acc [0,1] up; label-ECE [0,1] down. Also wall-clock/epoch.

Run: uv run lifted_hasrepeat.py --n 4 --epochs 10 --seeds 3
"""

import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

MNIST_ROOT = os.environ.get("MNIST_ROOT", os.path.expanduser("~/.cache/hott-nesy/mnist"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NC = 10

_TGT = [[] for _ in range(NC)]; _SRC = [[] for _ in range(NC)]
for _S in range(1 << NC):
    for _v in range(NC):
        if _S & (1 << _v):
            _TGT[_v].append(_S); _SRC[_v].append(_S ^ (1 << _v))
TGT = [torch.tensor(t) for t in _TGT]; SRC = [torch.tensor(s) for s in _SRC]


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


def p_all_distinct(p):                                   # p:[B,n,10] -> [B]
    B, n, _ = p.shape
    dp = p.new_zeros(B, 1 << NC); dp[:, 0] = 1.0
    for t in range(n):
        nd = p.new_zeros(B, 1 << NC); pt = p[:, t]
        for v in range(NC):
            nd[:, TGT[v].to(p.device)] += dp[:, SRC[v].to(p.device)] * pt[:, v:v + 1]
        dp = nd
    return dp.sum(1)


def load(train):
    ds = datasets.MNIST(MNIST_ROOT, train=train, download=True)
    x = ((ds.data.float() / 255.0 - 0.1307) / 0.3081).unsqueeze(1)
    return x, ds.targets.long()


def make_sets(y, n, n_sets, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(y), (n_sets, n), generator=g)         # natural (unbalanced)
    digs = y[idx]
    has_rep = torch.tensor([len(set(r.tolist())) < n for r in digs]).long()
    return idx, has_rep


def probs(model, imgs):
    B, n = imgs.shape[:2]
    return F.softmax(model(imgs.reshape(B * n, 1, 28, 28)), 1).reshape(B, n, NC)


def train(x, y, n, epochs, seed, n_sets=30000, lr=1e-3, bs=128):
    set_seed(seed); model = CNN().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx, lab = make_sets(y, n, n_sets, seed)
    et = 0.0
    for _ in range(epochs):
        t0 = time.time(); model.train(); perm = torch.randperm(n_sets)
        for i in range(0, n_sets, bs):
            b = perm[i:i + bs]
            p = probs(model, x[idx[b]].to(DEV))
            Prep = (1 - p_all_distinct(p)).clamp(1e-6, 1 - 1e-6)
            loss = F.binary_cross_entropy(Prep, lab[b].float().to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
        et += time.time() - t0
    return model, et / epochs


def ece(conf, correct, n_bins=15):
    edges = torch.linspace(0, 1, n_bins + 1); e = 0.0
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.any():
            e += m.float().mean() * (conf[m].mean() - correct[m].float().mean()).abs()
    return float(e)


@torch.no_grad()
def evaluate(model, x, y, n, n_sets=10000, seed=999, bs=2048):
    idx, lab = make_sets(y, n, n_sets, seed)
    dacc, P = [], []
    for i in range(0, n_sets, bs):
        ii = idx[i:i + bs]; p = probs(model, x[ii].to(DEV)).cpu()
        dacc.append((p.argmax(-1) == y[ii]).float().mean().item())
        P.append((1 - p_all_distinct(p.to(DEV))).cpu())
    P = torch.cat(P); T = lab
    conf = torch.where(P > 0.5, P, 1 - P); corr = (P > 0.5).long() == T
    return dict(concept_acc=float(np.mean(dacc)), label_acc=float(corr.float().mean()),
                label_ece=ece(conf, corr), rep_rate=float(T.float().mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4); ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--n_sets", type=int, default=30000)
    ap.add_argument("--out", default="results_lifted_hasrepeat.json")
    args = ap.parse_args()
    xtr, ytr = load(True); xte, yte = load(False)
    rs = []
    for s in range(args.seeds):
        m, et = train(xtr, ytr, args.n, args.epochs, s, n_sets=args.n_sets)
        r = evaluate(m, xte, yte, args.n); r["epoch_s"] = et; rs.append(r)
    summ = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
    print(f"MODEL: lifted-exact (CNN + subset-DP WMC)  n={args.n}  "
          f"has-repeat-rate={summ['rep_rate']:.3f} (majority baseline={max(summ['rep_rate'],1-summ['rep_rate']):.3f})")
    print(f"  concept-acc {summ['concept_acc']:.3f}  label-acc {summ['label_acc']:.3f}  "
          f"label-ECE {summ['label_ece']:.3f}  sec/epoch {summ['epoch_s']:.1f}")
    with open(args.out, "w") as f:
        json.dump(summ, f, indent=2)


if __name__ == "__main__":
    main()
