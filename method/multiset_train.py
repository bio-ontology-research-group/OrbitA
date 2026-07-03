"""
Does the cardinality (|Aut|) correction's advantage over flat WMC GROW with set size n?

Task: a SET of n MNIST images; the latent is the BAG (multiset) of digits. Data is generated
UNIFORMLY over bags (up-to-order). One shared CNN gives a per-image digit distribution. The
bag likelihood is computed exactly two ways:
    flat(M)      = sum over ordered tuples of M of prod_i p_i(.)      (what NeSyDM does; sum_M flat=1)
    corrected(M) = flat(M) * |Aut(M)|^lam / Z                         (cardinality / up-to-order)
where |Aut(M)| = prod_v (count_v!). We TRAIN one model with each loss and report bag accuracy
(fraction of sets whose guessed bag == true bag; range [0,1], higher better), split by whether
the true bag has a repeat. Hypothesis: the advantage grows with n (|Aut| varies more).

Run: uv run multiset_train.py --n 3 --noise 2.5 --lam 1.0 --seeds 3 --epochs 8
"""

import argparse
import itertools as it
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

MNIST_ROOT = os.environ.get("MNIST_ROOT", os.path.expanduser("~/.cache/hott-nesy/mnist"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NC = 10


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def aut(m):
    p = 1
    for v in set(m):
        p *= math.factorial(m.count(v))
    return p


def build_struct(n):
    """Enumerate tuples and bags for set size n; precompute index tensors."""
    tuples = list(it.product(range(NC), repeat=n))                  # NC^n
    multisets = list(it.combinations_with_replacement(range(NC), n))
    ms_id = {m: i for i, m in enumerate(multisets)}
    tup = torch.tensor(tuples, dtype=torch.long)                    # [T, n]
    tup_ms = torch.tensor([ms_id[tuple(sorted(t))] for t in tuples])  # [T]
    auts = torch.tensor([float(aut(m)) for m in multisets])         # [NM]
    hasrep = torch.tensor([len(set(m)) < n for m in multisets])     # [NM]
    return dict(n=n, tup=tup, tup_ms=tup_ms, aut=auts, hasrep=hasrep,
                multisets=multisets, ms_id=ms_id, NM=len(multisets))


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


def make_sets(by_digit, st, n_sets, seed):
    g = random.Random(seed)
    n = st["n"]; M = st["multisets"]
    idx = torch.zeros(n_sets, n, dtype=torch.long)
    ms = torch.zeros(n_sets, dtype=torch.long)
    for j in range(n_sets):
        m = M[g.randrange(len(M))]              # UNIFORM over bags
        digs = list(m); g.shuffle(digs)
        for k, d in enumerate(digs):
            pool = by_digit[d]
            idx[j, k] = pool[g.randrange(len(pool))]
        ms[j] = st["ms_id"][m]
    return idx, ms


def bag_logprobs(model, imgs, st, lam):
    """log flat[B,NM] and log corrected[B,NM] from the n per-image distributions."""
    B, n = imgs.shape[0], st["n"]
    p = F.softmax(model(imgs.reshape(B * n, 1, 28, 28)), 1).reshape(B, n, NC)
    tup = st["tup"].to(imgs.device)                         # [T,n]
    prod = torch.ones(B, tup.shape[0], device=imgs.device)  # [B,T]
    for k in range(n):
        prod = prod * p[:, k][:, tup[:, k]]
    flat = torch.zeros(B, st["NM"], device=imgs.device)
    flat.index_add_(1, st["tup_ms"].to(imgs.device), prod)  # [B,NM], sums to 1
    card = flat * st["aut"].to(imgs.device).pow(lam)
    card = card / card.sum(1, keepdim=True)
    return flat.clamp_min(1e-12).log(), card.clamp_min(1e-12).log()


def train(x, by_digit, st, epochs, seed, corrected, noise, lam, n_sets=30000, lr=1e-3, bs=256,
          log_path=None):
    set_seed(seed)
    model = CNN().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx, ms = make_sets(by_digit, st, n_sets, seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_sets)
        t0 = time.time(); tot = 0.0; nb = 0
        for i in range(0, n_sets, bs):
            b = perm[i:i + bs]
            imgs = x[idx[b]].to(DEV); tgt = ms[b].to(DEV)
            if noise > 0:
                imgs = imgs + noise * torch.randn_like(imgs)
            lf, lc = bag_logprobs(model, imgs, st, lam)
            loss = F.nll_loss(lc if corrected else lf, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1
        if log_path is not None:                                 # training log -> file (hygiene rule)
            with open(log_path, "a") as f:
                f.write(f"epoch {ep}\ttrain_nll {tot / nb:.6f}\ttime_s {time.time() - t0:.1f}\n")
    model.eval()
    return model


def ece(conf, correct, n_bins=15):
    """Expected Calibration Error in [0,1], lower=better. conf,correct are 1D tensors."""
    edges = torch.linspace(0, 1, n_bins + 1)
    e = 0.0
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.any():
            e += m.float().mean() * (conf[m].mean() - correct[m].float().mean()).abs()
    return float(e)


@torch.no_grad()
def evaluate(model, x, by_digit, st, corrected, noise, lam, n_sets=10000, seed=999, bs=1024):
    idx, ms = make_sets(by_digit, st, n_sets, seed)
    probs = []
    for i in range(0, n_sets, bs):
        imgs = x[idx[i:i + bs]].to(DEV)
        if noise > 0:
            imgs = imgs + noise * torch.randn_like(imgs)
        lf, lc = bag_logprobs(model, imgs, st, lam)
        probs.append((lc if corrected else lf).exp().cpu())
    probs = torch.cat(probs)                        # [N, NM] full predicted bag distribution
    pred = probs.argmax(1); conf = probs.max(1).values
    rep = st["hasrep"]; tr = rep[ms]; pr = rep[pred]; ok = pred == ms
    summ = dict(overall=float(ok.float().mean()),
                on_distinct=float(ok[~tr].float().mean()),
                on_repeat=float(ok[tr].float().mean()),
                ece=ece(conf, ok),
                ece_repeat=ece(conf[tr], ok[tr]),
                pred_distinct=float((~pr).float().mean()),
                true_distinct=float((~tr).float().mean()))
    # raw per-instance predictions: full prob vector + true id (any metric computable post-hoc)
    raw = dict(probs=probs.numpy().astype(np.float32), true_ms=ms.numpy().astype(np.int64))
    return summ, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--noise", type=float, default=2.5)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--out", default="results_multiset_train.json")
    ap.add_argument("--outdir", default="runs/multiset",
                    help="dir for per-instance predictions (.npz) and training logs (.log)")
    args = ap.parse_args()
    st = build_struct(args.n)
    tag = f"n{args.n}_noise{args.noise:g}_lam{args.lam:g}"
    preddir = os.path.join(args.outdir, tag, "preds"); logdir = os.path.join(args.outdir, tag, "logs")
    os.makedirs(preddir, exist_ok=True); os.makedirs(logdir, exist_ok=True)
    print(f"device={DEV}  n={args.n}  bags={st['NM']}  tuples={st['tup'].shape[0]}  "
          f"noise={args.noise} lam={args.lam} seeds={args.seeds}  outdir={args.outdir}/{tag}")

    # meta (bag definitions) once -> lets any metric be recomputed from saved probs later
    np.savez_compressed(os.path.join(args.outdir, tag, "meta.npz"),
                        multisets=np.array(st["multisets"], dtype=np.int64),
                        aut=st["aut"].numpy(), hasrep=st["hasrep"].numpy(),
                        n=args.n, noise=args.noise, lam=args.lam)

    x, by_digit = load(True); xte, byte = load(False)
    rows = {"flat": [], "corrected": []}
    for s in range(args.seeds):
        for key, corrected in (("flat", False), ("corrected", True)):
            log_path = os.path.join(logdir, f"{key}_seed{s}.log")
            open(log_path, "w").close()
            m = train(x, by_digit, st, args.epochs, s, corrected, args.noise, args.lam, log_path=log_path)
            summ_r, raw = evaluate(m, xte, byte, st, corrected, args.noise, args.lam)
            np.savez_compressed(os.path.join(preddir, f"{key}_seed{s}.npz"),
                                probs=raw["probs"], true_ms=raw["true_ms"])
            rows[key].append(summ_r)

    summ = {k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} for k, v in rows.items()}
    gap_rep = summ["corrected"]["on_repeat"] - summ["flat"]["on_repeat"]
    gap_all = summ["corrected"]["overall"] - summ["flat"]["overall"]
    gap_ece = summ["corrected"]["ece"] - summ["flat"]["ece"]
    print(f"\n=== MODEL: our CNN + exact bag-WMC. n={args.n}  noise={args.noise} lam={args.lam}  "
          f"(true all-distinct frac={summ['flat']['true_distinct']:.3f}) ===")
    print("  acc in [0,1] HIGHER better | ECE in [0,1] LOWER better")
    print("  counting        acc-overall  acc-distinct  acc-repeat | ECE-all  ECE-repeat  pred-distinct")
    for k in ("flat", "corrected"):
        r = summ[k]
        lbl = "flat-WMC(std)" if k == "flat" else "corrected(Aut)"
        print(f"  {lbl:<15} {r['overall']:.3f}        {r['on_distinct']:.3f}        "
              f"{r['on_repeat']:.3f}    | {r['ece']:.3f}    {r['ece_repeat']:.3f}      {r['pred_distinct']:.3f}")
    print(f"  GAP corrected-flat:  acc-overall {gap_all:+.3f}  acc-repeat {gap_rep:+.3f}  "
          f"ECE-all {gap_ece:+.3f} (negative = corrected better calibrated)")

    summ["gap_overall"] = gap_all; summ["gap_on_repeat"] = gap_rep; summ["gap_ece"] = gap_ece; summ["n"] = args.n
    with open(args.out, "w") as f:
        json.dump(summ, f, indent=2)
    print(f"wrote {args.out}  |  predictions+logs under {args.outdir}/{tag}")


if __name__ == "__main__":
    main()
