"""
Has-a-repeat over a VARIABLE-size set: a minimal test of joint vs per-image modelling
on a relational task whose set size varies.

A set of n MNIST images, n ~ {2,3,4} mixed within each batch. Label = 1 if any two
digits coincide ("has a repeat"). "Has a repeat" is preserved by every digit relabeling
(S_10), so digit values are fully unidentifiable -- the signal is purely RELATIONAL. We
keep n variable on purpose: that is where the homotopy/1-n! factor actually moves and
where the circuit stops being a plain dot product (P(all distinct) is a permanent).

  base    per-image CNN -> digit posterior -> exact WMC P(repeat)=1-P(all distinct),
          with P(all distinct) computed by a subset-DP over the 10 values (any n, masked).
  joint   per-image CNN -> embeddings -> symmetric pool (sum,max) -> MLP -> P(repeat).
          Variable n for free; permutation-invariant by construction (no shuffling).

Run: uv run same_set.py --seeds 3 --epochs 10 --out results_same_set.json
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
NMAX = 4
SIZES = [2, 3, 4]

# --- subset-DP scatter tables: for each value v, the states S' containing v and S'\{v}.
_TGT = [[] for _ in range(NC)]   # states with bit v set
_SRC = [[] for _ in range(NC)]   # corresponding predecessor S' ^ (1<<v)
for _S in range(1 << NC):
    for _v in range(NC):
        if _S & (1 << _v):
            _TGT[_v].append(_S); _SRC[_v].append(_S ^ (1 << _v))
TGT = [torch.tensor(t, dtype=torch.long) for t in _TGT]
SRC = [torch.tensor(s, dtype=torch.long) for s in _SRC]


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


class JointSet(nn.Module):
    """Shared CNN encoder + symmetric (sum,max) pool over the set -> P(repeat)."""
    def __init__(self):
        super().__init__()
        self.enc = CNN()
        self.mlp = nn.Sequential(nn.Linear(2 * 64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, imgs, mask):                 # imgs [B,NMAX,1,28,28], mask [B,NMAX]
        B, N = imgs.shape[:2]
        e = self.enc.feats(imgs.reshape(B * N, 1, 28, 28)).reshape(B, N, 64)
        m = mask.unsqueeze(-1)
        ssum = (e * m).sum(1)
        smax = (e.masked_fill(m == 0, -1e9)).max(1).values
        return torch.sigmoid(self.mlp(torch.cat([ssum, smax], 1))).squeeze(1)


def p_all_distinct(p, mask):
    """Exact P(all real images distinct) via subset-DP over 10 values. p [B,NMAX,NC]."""
    B = p.shape[0]
    dp = p.new_zeros(B, 1 << NC); dp[:, 0] = 1.0
    for t in range(NMAX):
        nd = p.new_zeros(B, 1 << NC)
        pt = p[:, t, :]                            # [B,NC]
        for v in range(NC):
            nd[:, TGT[v]] += dp[:, SRC[v]] * pt[:, v:v + 1]
        mt = mask[:, t:t + 1]                       # 1 -> advance, 0 -> keep dp
        dp = mt * nd + (1 - mt) * dp
    return dp.sum(1)                                # surviving mass = all-distinct


def load(train):
    ds = datasets.MNIST(MNIST_ROOT, train=train, download=True)
    x = ((ds.data.float() / 255.0 - 0.1307) / 0.3081).unsqueeze(1)
    return x, ds.targets.long()


def make_sets(y, n_sets, seed):
    """Balanced 'has a repeat' sets of variable size; returns idx [N,NMAX], mask, label."""
    g = random.Random(seed)
    pools = [(y == v).nonzero().flatten().tolist() for v in range(NC)]
    idx = torch.full((n_sets, NMAX), -1, dtype=torch.long)
    mask = torch.zeros(n_sets, NMAX); label = torch.zeros(n_sets)
    for j in range(n_sets):
        n = g.choice(SIZES)
        if g.random() < 0.5:                       # force a repeat
            vals = [g.randrange(NC) for _ in range(n)]
            vals[1] = vals[0]                       # guarantee a collision
            label[j] = 1.0
        else:                                       # all distinct
            vals = g.sample(range(NC), n)
            label[j] = 0.0
        g.shuffle(vals)
        for t, v in enumerate(vals):
            idx[j, t] = g.choice(pools[v]); mask[j, t] = 1.0
    return idx, mask, label


def gather(x, idx):
    safe = idx.clamp_min(0)
    return x[safe.reshape(-1)].reshape(idx.shape[0], NMAX, 1, 28, 28)


def train(x, y, epochs, seed, joint, n_sets=40000, lr=1e-3, bs=256):
    set_seed(seed)
    model = (JointSet() if joint else CNN()).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx, mask, label = make_sets(y, n_sets, seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_sets)
        for i in range(0, n_sets, bs):
            b = perm[i:i + bs]
            imgs = gather(x, idx[b]).to(DEV); m = mask[b].to(DEV); lab = label[b].to(DEV)
            if joint:
                P = model(imgs, m).clamp(1e-6, 1 - 1e-6)
            else:
                logits = model(imgs.reshape(-1, 1, 28, 28)).reshape(-1, NMAX, NC)
                p = F.softmax(logits, -1)
                P = (1 - p_all_distinct(p, m)).clamp(1e-6, 1 - 1e-6)
            loss = F.binary_cross_entropy(P, lab)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


@torch.no_grad()
def eval_acc(model, x, y, joint, n_sets=12000, seed=999, bs=1024):
    idx, mask, label = make_sets(y, n_sets, seed)
    preds = []
    for i in range(0, n_sets, bs):
        imgs = gather(x, idx[i:i + bs]).to(DEV); m = mask[i:i + bs].to(DEV)
        if joint:
            P = model(imgs, m)
        else:
            p = F.softmax(model(imgs.reshape(-1, 1, 28, 28)).reshape(-1, NMAX, NC), -1)
            P = 1 - p_all_distinct(p, m)
        preds.append((P.cpu() > 0.5).float())
    pred = torch.cat(preds)
    acc = float((pred == label).float().mean())
    # accuracy by set size
    by = {}
    sizes = mask.sum(1).long()
    for n in SIZES:
        sel = sizes == n
        by[n] = float((pred[sel] == label[sel]).float().mean())
    return acc, by


@torch.no_grad()
def digit_rs(model, x, y, bs=4096):
    """base only: is the per-image labeling the TRUE digits or an arbitrary permutation?

    Returns (conf, entropy, raw_acc, perm_acc). raw_acc = argmax vs true label;
    perm_acc = accuracy under the best bijective relabel (Hungarian on the 10x10
    confusion). raw low + perm high => the model clustered the digits correctly but
    committed to a SPURIOUS naming -- the reasoning shortcut made concrete.
    """
    from scipy.optimize import linear_sum_assignment
    confs, ents, preds = [], [], []
    for i in range(0, len(x), bs):
        p = F.softmax(model(x[i:i + bs].to(DEV)), 1).cpu().numpy()
        confs.append(p.max(1))
        ents.append([-sum(v * math.log(v) for v in row if v > 1e-12) for row in p])
        preds.append(p.argmax(1))
    pred = np.concatenate(preds); true = y.numpy()
    raw = float((pred == true).mean())
    conf_mat = np.zeros((NC, NC))                       # [pred, true]
    for pr, tr in zip(pred, true):
        conf_mat[pr, tr] += 1
    ri, ci = linear_sum_assignment(-conf_mat)           # best pred->true bijection
    remap = {int(r): int(c) for r, c in zip(ri, ci)}
    perm = float((np.array([remap[p] for p in pred]) == true).mean())
    return (float(np.concatenate(confs).mean()), float(np.concatenate(ents).mean()),
            raw, perm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--n_sets", type=int, default=40000)
    ap.add_argument("--out", default="results_same_set.json")
    args = ap.parse_args()
    print(f"device={DEV}  task=has-a-repeat  n~{SIZES}  G=S10(unidentifiable)  seeds={args.seeds}")

    xtr, ytr = load(True); xte, yte = load(False)
    res = {"base (per-image WMC)": [], "joint (DeepSets)": []}
    for s in range(args.seeds):
        mb = train(xtr, ytr, args.epochs, s, joint=False, n_sets=args.n_sets)
        acc, by = eval_acc(mb, xte, yte, joint=False)
        c, e, raw, perm = digit_rs(mb, xte, yte)
        res["base (per-image WMC)"].append((acc, by, c, e, raw, perm))
        mj = train(xtr, ytr, args.epochs, s, joint=True, n_sets=args.n_sets)
        acc, by = eval_acc(mj, xte, yte, joint=True)
        res["joint (DeepSets)"].append((acc, by, *(float("nan"),) * 4))

    nan = float("nan")
    summary = {}
    for name, rs in res.items():
        summary[name] = dict(
            acc=float(np.mean([r[0] for r in rs])),
            acc_by_size={n: float(np.mean([r[1][n] for r in rs])) for n in SIZES},
            base_digit_conf=float(np.nanmean([r[2] for r in rs] or [nan])),
            base_digit_entropy=float(np.nanmean([r[3] for r in rs] or [nan])),
            base_digit_acc_raw=float(np.nanmean([r[4] for r in rs] or [nan])),
            base_digit_acc_perm=float(np.nanmean([r[5] for r in rs] or [nan])))

    print("\n===================== SUMMARY =====================")
    print(f"has-a-repeat  seeds={args.seeds}  epochs={args.epochs}  (ln10={math.log(10):.2f}, chance digit=0.10)")
    print("  method                      acc  | n=2   n=3   n=4 | digit: conf  ent  raw  up-to-perm")
    for name, r in summary.items():
        bs = r["acc_by_size"]
        print(f"  {name:<26}{r['acc']:.3f} | {bs[2]:.3f} {bs[3]:.3f} {bs[4]:.3f} |"
              f"  {r['base_digit_conf']:.3f} {r['base_digit_entropy']:.3f} "
              f"{r['base_digit_acc_raw']:.3f} {r['base_digit_acc_perm']:.3f}")
    print("\nReading: both detect 'has a repeat' across sizes. base commits to a labeling with")
    print("near-zero entropy; if raw digit-acc is low but up-to-perm is high, that labeling is")
    print("a correct CLUSTERING with a SPURIOUS naming -- the RS made concrete. joint detects")
    print("coincidence relationally with no digit commitment, and handles variable n for free.")

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
