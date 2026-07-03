"""
Set-MNIST, count-of-evens (exchangeable-set reasoning shortcut).

Input: an unordered set of n MNIST digit images. Label: the NUMBER of even digits.
The label depends only on PARITY, so within {0,2,4,6,8} and within {1,3,5,7,9} the exact
digit is unidentifiable -- a reasoning shortcut. Orbits (confusion sets) = the two parity
classes (size 5); parity is identifiable.

Perception is per-image (a CNN). The label is produced by a differentiable circuit:
per-image even-probability q_i, then the count-of-evens distribution is the
Poisson-binomial (convolution of the q_i Bernoullis). Permutation-invariant by
construction (per-image CNN + symmetric convolution).

Methods (orbit = parity class; selectable via --methods):
  base        per-image 10-way digit posterior
  orbit       base symmetrized within each parity class (inference-time orbit-average)
  arch        factorized head: parity (shape) x within-parity (uniform by construction)
  bears       diversity-trained ensemble (Marconato 2024), averaged
  nesydm      masked discrete diffusion (van Krieken 2025); exact-convolution L_y

Run: uv run set_mnist.py --n 3 --seeds 5 --epochs 12 --methods base,orbit,arch,bears,nesydm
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
EVENS = [0, 2, 4, 6, 8]
ODDS = [1, 3, 5, 7, 9]
MASK = NC  # mask token for nesydm


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ---------------- perception ----------------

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
        self.parity_head = nn.Linear(64, 2)
        self.within_head = nn.Linear(64, NC)

    def forward(self, x):
        e = self.feats(x)
        return self.parity_head(e), self.within_head(e)


class SetDenoiser(nn.Module):
    """Per-image masked-diffusion denoiser, conditioned on the other images' tokens."""
    def __init__(self, E=64, H=128):
        super().__init__()
        self.cnn = CNN(nout=NC)
        self.tok = nn.Embedding(NC + 1, E)
        self.tmlp = nn.Sequential(nn.Linear(1, E), nn.SiLU(), nn.Linear(E, E))
        self.comb = nn.Sequential(nn.Linear(64 + 3 * E, H), nn.SiLU(), nn.Linear(H, H), nn.SiLU())
        self.head = nn.Linear(H, NC)

    def forward(self, imgs, ct, t):
        B, n = ct.shape
        h = self.cnn.feats(imgs.reshape(B * n, 1, 28, 28)).view(B, n, -1)
        e_self = self.tok(ct)
        e_ctx = e_self.sum(1, keepdim=True).expand(-1, n, -1)
        et = self.tmlp(t[:, None]).unsqueeze(1).expand(B, n, -1)
        z = self.comb(torch.cat([h, e_self, e_ctx, et], -1))
        return self.head(z)


# ---------------- data + circuit ----------------

def load(train):
    ds = datasets.MNIST(MNIST_ROOT, train=train, download=True)
    x = ((ds.data.float() / 255.0 - 0.1307) / 0.3081).unsqueeze(1)
    return x, ds.targets.long()


def make_sets(y, n, n_sets, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(y), (n_sets, n), generator=g)
    return idx, (y[idx] % 2 == 0).sum(1)


def count_dist(qeven):
    """qeven [B,n] -> count-of-evens distribution [B,n+1] (Poisson-binomial)."""
    B, n = qeven.shape
    dist = qeven.new_ones(B, 1)
    for i in range(n):
        q = qeven[:, i:i + 1]
        dist = F.pad(dist * (1 - q), (0, 1)) + F.pad(dist * q, (1, 0))
    return dist


# ---------------- training: base / arch / bears ----------------

def train(x, y, n, n_sets, epochs, seed, factorized=False, prev_models=None, g1=0.0, g2=0.0,
          lr=1e-3, bs=256):
    set_seed(seed)
    model = (FactCNN() if factorized else CNN()).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx, label = make_sets(y, n, n_sets, seed)
    nS = idx.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(nS)
        for i in range(0, nS, bs):
            b = perm[i:i + bs]
            imgs = x[idx[b].reshape(-1)].to(DEV)
            if factorized:
                a, _ = model(imgs)
                q = F.softmax(a, dim=1)[:, 0].view(len(b), n)
                loss = F.nll_loss(torch.log(count_dist(q).clamp_min(1e-8)), label[b].to(DEV))
            else:
                p = F.softmax(model(imgs), dim=1)
                q = p[:, EVENS].sum(1).view(len(b), n)
                loss = F.nll_loss(torch.log(count_dist(q).clamp_min(1e-8)), label[b].to(DEV))
                if prev_models:
                    with torch.no_grad():
                        pbar = torch.zeros_like(p)
                        for m in prev_models:
                            pbar += F.softmax(m(imgs), dim=1)
                        pbar = (pbar / len(prev_models)).clamp_min(1e-6)
                    kl = (p * (torch.log(p.clamp_min(1e-7)) - torch.log(pbar))).sum(1).mean()
                    ent = -(p * torch.log(p.clamp_min(1e-7))).sum(1).mean()
                    loss = loss - g1 * kl - g2 * ent
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def post_base(model, x, bs=4096):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(F.softmax(model(x[i:i + bs].to(DEV)), dim=1).cpu())
    return torch.cat(out)


def symmetrize_parity(p):
    out = p.clone()
    out[:, EVENS] = p[:, EVENS].mean(1, keepdim=True)
    out[:, ODDS] = p[:, ODDS].mean(1, keepdim=True)
    return out


def post_arch(model, x, bs=4096):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            a, _ = model(x[i:i + bs].to(DEV))
            pi = F.softmax(a, dim=1).cpu()
            p = torch.zeros(pi.shape[0], NC)
            p[:, EVENS] = pi[:, 0:1] / len(EVENS)
            p[:, ODDS] = pi[:, 1:2] / len(ODDS)
            out.append(p)
    return torch.cat(out)


# ---------------- NeSyDM ----------------

def denoiser_pi(model, imgs, ct, t):
    pi = F.softmax(model(imgs, ct, t), dim=-1)
    known = ct < NC
    if known.any():
        oh = F.one_hot(ct.clamp(max=NC - 1), NC).float()
        pi = torch.where(known.unsqueeze(-1), oh, pi)
    return pi


@torch.no_grad()
def var_sample(model, imgs, y):
    """Sample n digits with exactly y evens, from the fully-masked denoiser marginals."""
    B, n = imgs.shape[0], imgs.shape[1]
    ct = imgs.new_full((B, n), MASK, dtype=torch.long)
    pi = denoiser_pi(model, imgs, ct, torch.ones(B, device=imgs.device))   # [B,n,NC]
    qe = pi[:, :, EVENS].sum(-1).clamp(1e-4, 1 - 1e-4)                      # [B,n] P(even)
    odds = qe / (1 - qe)                                                    # weights for "even"
    c0 = torch.zeros(B, n, dtype=torch.long, device=imgs.device)
    pe = pi[:, :, EVENS] / pi[:, :, EVENS].sum(-1, keepdim=True).clamp_min(1e-8)
    po = pi[:, :, ODDS] / pi[:, :, ODDS].sum(-1, keepdim=True).clamp_min(1e-8)
    EV = torch.tensor(EVENS, device=imgs.device); OD = torch.tensor(ODDS, device=imgs.device)
    for bi in range(B):
        k = int(y[bi].item())
        even_pos = (torch.multinomial(odds[bi], k, replacement=False) if 0 < k < n
                    else (torch.arange(n, device=imgs.device) if k == n
                          else torch.tensor([], dtype=torch.long, device=imgs.device)))
        is_even = torch.zeros(n, dtype=torch.bool, device=imgs.device)
        is_even[even_pos] = True
        for j in range(n):
            if is_even[j]:
                c0[bi, j] = EV[torch.multinomial(pe[bi, j], 1)]
            else:
                c0[bi, j] = OD[torch.multinomial(po[bi, j], 1)]
    return c0


def train_nesydm(x, y, n, n_sets, epochs, seed, gamma_c=2e-5, gamma_h=0.05, lr=3e-4, bs=128):
    set_seed(seed)
    model = SetDenoiser().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx, label = make_sets(y, n, n_sets, seed)
    nS = idx.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(nS)
        for i in range(0, nS, bs):
            b = perm[i:i + bs]
            imgs = x[idx[b].reshape(-1)].view(len(b), n, 1, 28, 28).to(DEV)
            yi = label[b].to(DEV)
            t = torch.rand(len(b), device=DEV).clamp_min(0.02)
            c0 = var_sample(model, imgs, yi)
            ctmask = torch.rand(c0.shape, device=DEV) > (1 - t)[:, None]
            ct = torch.where(ctmask, torch.full_like(c0, MASK), c0)
            pi = denoiser_pi(model, imgs, ct, t)                             # [B,n,NC]
            logpc = torch.log(pi.gather(2, c0.unsqueeze(2)).squeeze(2).clamp_min(1e-8)).mean(1)
            qe = pi[:, :, EVENS].sum(-1)
            logpy = torch.log(count_dist(qe).gather(1, yi.unsqueeze(1)).squeeze(1).clamp_min(1e-8))
            pim = denoiser_pi(model, imgs, torch.full_like(ct, MASK), torch.ones(len(b), device=DEV))
            Hq = -(pim * torch.log(pim.clamp_min(1e-8))).sum(-1).mean()
            tw = 1.0 / t
            loss = (-logpy * tw).mean() + gamma_c * (-logpc * tw).mean() - gamma_h * Hq
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def post_nesydm(model, x, n, bs=512):
    out = []
    for i in range(0, len(x), bs):
        img = x[i:i + bs].to(DEV)
        imgs = img.unsqueeze(1).expand(-1, n, -1, -1, -1).contiguous()       # pad to n slots
        ct = imgs.new_full((imgs.shape[0], n), MASK, dtype=torch.long)
        pi = denoiser_pi(model, imgs, ct, torch.ones(imgs.shape[0], device=DEV))
        out.append(pi[:, 0].cpu())
    return torch.cat(out)


# ---------------- metrics ----------------

def ece(conf, correct, n_bins=10):
    conf = np.asarray(conf); correct = np.asarray(correct, float)
    e = 0.0
    for k in range(n_bins):
        lo, hi = k / n_bins, (k + 1) / n_bins
        m = (conf > lo) & (conf <= hi) if k > 0 else (conf >= lo) & (conf <= hi)
        if m.sum():
            e += (m.sum() / len(conf)) * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def digit_metrics(p, d_true, tol=1e-9):
    p = np.asarray(p); d_true = np.asarray(d_true)
    conf = p.max(1)
    exp_correct, ent, par_ok = [], [], []
    for row, t in zip(p, d_true):
        c = row.max()
        winners = [i for i in range(NC) if row[i] >= c - tol]
        exp_correct.append((1.0 / len(winners)) if t in winners else 0.0)
        ent.append(-sum(v * math.log(v) for v in row if v > 1e-12))
        pe = sum(row[d] for d in EVENS); po = sum(row[d] for d in ODDS)
        par_ok.append(1.0 if (pe >= po) == (t % 2 == 0) else 0.0)
    return dict(digit_acc=float(np.mean(exp_correct)), digit_ece=ece(conf, exp_correct),
                digit_conf=float(conf.mean()), digit_entropy=float(np.mean(ent)),
                parity_acc=float(np.mean(par_ok)))


def count_acc_base(model, x, y, n, factorized=False, nesydm=False, n_sets=4000, seed=999, bs=4096):
    idx, label = make_sets(y, n, n_sets, seed)
    q = torch.empty(len(x))
    with torch.no_grad():
        for i in range(0, len(x), bs):
            img = x[i:i + bs].to(DEV)
            if nesydm:
                imgs = img.unsqueeze(1).expand(-1, n, -1, -1, -1).contiguous()
                ct = imgs.new_full((imgs.shape[0], n), MASK, dtype=torch.long)
                pim = denoiser_pi(model, imgs, ct, torch.ones(imgs.shape[0], device=DEV))
                q[i:i + bs] = pim[:, 0, EVENS].sum(-1).cpu()
            elif factorized:
                a, _ = model(img); q[i:i + bs] = F.softmax(a, dim=1)[:, 0].cpu()
            else:
                q[i:i + bs] = F.softmax(model(img), dim=1)[:, EVENS].sum(1).cpu()
    return float((count_dist(q[idx]).argmax(1) == label).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--train_sets", type=int, default=30000)
    ap.add_argument("--methods", default="base,orbit,arch,bears,nesydm")
    ap.add_argument("--bears_k", type=int, default=5)
    ap.add_argument("--bears_g1", type=float, default=0.1)
    ap.add_argument("--bears_g2", type=float, default=0.0)
    ap.add_argument("--nesydm_gh", type=float, default=0.05)
    ap.add_argument("--out", default="results_setmnist.json")
    args = ap.parse_args()
    methods = args.methods.split(",")
    print(f"device={DEV}  n={args.n}  seeds={args.seeds}  epochs={args.epochs}  methods={methods}")

    xtr, ytr = load(True)
    xte, yte = load(False)

    rows = {}

    def add(name, dm_list, count_list):
        rows[name] = dict(
            count_acc=float(np.mean(count_list)),
            parity_acc=float(np.mean([r["parity_acc"] for r in dm_list])),
            digit_acc=float(np.mean([r["digit_acc"] for r in dm_list])),
            digit_ece=float(np.mean([r["digit_ece"] for r in dm_list])),
            digit_conf=float(np.mean([r["digit_conf"] for r in dm_list])),
            digit_entropy=float(np.mean([r["digit_entropy"] for r in dm_list])))

    if {"base", "orbit"} & set(methods):
        b_dm, o_dm, b_ct = [], [], []
        for s in range(args.seeds):
            m = train(xtr, ytr, args.n, args.train_sets, args.epochs, s)
            p = post_base(m, xte)
            b_dm.append(digit_metrics(p, yte)); o_dm.append(digit_metrics(symmetrize_parity(p), yte))
            b_ct.append(count_acc_base(m, xte, yte, args.n))
        if "base" in methods: add("base", b_dm, b_ct)
        if "orbit" in methods: add("orbit", o_dm, b_ct)

    if "arch" in methods:
        dm, ct = [], []
        for s in range(args.seeds):
            m = train(xtr, ytr, args.n, args.train_sets, args.epochs, s, factorized=True)
            dm.append(digit_metrics(post_arch(m, xte), yte))
            ct.append(count_acc_base(m, xte, yte, args.n, factorized=True))
        add("arch", dm, ct)

    if "bears" in methods:
        dm, ct = [], []
        for s in range(args.seeds):
            members, prev = [], []
            for k in range(args.bears_k):
                m = train(xtr, ytr, args.n, args.train_sets, args.epochs, 100 + k,
                          prev_models=prev if k > 0 else None, g1=args.bears_g1, g2=args.bears_g2)
                members.append(m); prev = members
            p = torch.stack([post_base(m, xte) for m in members]).mean(0)
            dm.append(digit_metrics(p, yte))
            qs = torch.stack([F.softmax(_logits(m, xte), 1)[:, EVENS].sum(1) for m in members]).mean(0)
            idx, label = make_sets(yte, args.n, 4000, 999)
            ct.append(float((count_dist(qs[idx]).argmax(1) == label).float().mean()))
        add(f"bears (k={args.bears_k})", dm, ct)

    if "nesydm" in methods:
        dm, ct = [], []
        for s in range(args.seeds):
            m = train_nesydm(xtr, ytr, args.n, args.train_sets, args.epochs, s, gamma_h=args.nesydm_gh)
            dm.append(digit_metrics(post_nesydm(m, xte, args.n), yte))
            ct.append(count_acc_base(m, xte, yte, args.n, nesydm=True))
        add(f"nesydm (gH={args.nesydm_gh:g})", dm, ct)

    print("\n===================== SUMMARY =====================")
    print(f"set_mnist count-of-evens  n={args.n}  seeds={args.seeds}  epochs={args.epochs}")
    print("  method                        count  parity | digit: acc  conf  ece  entropy")
    for name, r in rows.items():
        print(f"  {name:<28}{r['count_acc']:.3f}  {r['parity_acc']:.3f} |  "
              f"{r['digit_acc']:.3f} {r['digit_conf']:.3f} {r['digit_ece']:.3f} {r['digit_entropy']:.3f}")
    print(f"\nReading: parity identifiable (parity-acc high, count-acc preserved); exact digit not. "
          f"base overconfident within parity (digit-ece high, entropy low); orbit/arch uniform-"
          f"within-parity (conf->0.2, entropy->ln5={math.log(5):.3f}). target digit-entropy = ln5.")

    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {args.out}")


def _logits(model, x, bs=4096):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(model(x[i:i + bs].to(DEV)).cpu())
    return torch.cat(out)


if __name__ == "__main__":
    main()
