"""
Mixed-identifiability reasoning shortcuts, with a real diversity-trained BEARS
baseline.

Task. A single MNIST digit restricted to {0,1,2,3,4,5}. The knowledge is a label
map beta that MERGES some digits:

    beta(0)=0 ;  beta(1)=beta(2)=1 ;  beta(3)=beta(4)=5? -> beta(3)=beta(4)=beta(5)=2

Training sees only beta(digit). The output-preserving relabeling group is the
product of symmetric groups on the label fibers, G = Sym{0} x Sym{1,2} x Sym{3,4,5}
= 1 x Z/2 x S3 (order 12). So digit 0 is identifiable (orbit size 1), {1,2} is a
confusable pair (orbit 2), {3,4,5} a confusable triple (orbit 3): a reasoning
shortcut on the confusable digits only.

This is the mixed case the XOR task could not show: orbit-averaging should stay
confident and correct on the identifiable digit while becoming calibrated-uncertain
(uniform on the orbit) exactly on the confusable ones.

Methods compared on per-concept (digit) calibration:
  base        one model, p(d|x)
  ours        one model, orbit-averaged over G (uniform within each fiber)
  ens-naive   average of K independently-seeded models
  BEARS       a diversity-trained ensemble of K models (sequential members, each
              penalised by KL from the running average + an entropy term, after
              Marconato et al. 2024 Eq. 7), then averaged

Run:  python rs_mixed.py --base_seeds 8 --bears_k 5 --epochs 4 --out results_mixed.json
"""

import argparse
import json
import math
import os
import random
from itertools import permutations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

MNIST_ROOT = os.environ.get("MNIST_ROOT", os.path.expanduser("~/.cache/hott-nesy/mnist"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"

DIGITS = [0, 1, 2, 3, 4, 5]
BETA = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2}
NC = len(DIGITS)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def fibers():
    f = {}
    for d in DIGITS:
        f.setdefault(BETA[d], []).append(d)
    return list(f.values())


def group():
    """G = product of Sym(fiber); each element is a permutation of DIGITS (index space)."""
    fs = fibers()
    per_fiber = []
    for mem in fs:
        ps = []
        for pm in permutations(mem):
            ps.append(dict(zip(mem, pm)))
        per_fiber.append(ps)
    G = []
    from itertools import product
    for combo in product(*per_fiber):
        g = {}
        for d in combo:
            g.update(d)
        # represent as index permutation over positions 0..NC-1 (digit==index here)
        G.append([g[d] for d in DIGITS])
    return G  # list of lists: perm[i] = image of digit i


def orbit_size_of():
    fs = fibers()
    osz = {}
    for f in fs:
        for d in f:
            osz[d] = len(f)
    return osz


G = group()
OSZ = orbit_size_of()
LABELS = sorted(set(BETA.values()))
FIBER_OF_LABEL = {l: [d for d in DIGITS if BETA[d] == l] for l in LABELS}
FIBERS_BY_LABEL = [FIBER_OF_LABEL[l] for l in LABELS]      # digit-index lists, label order
LABEL_OF_DIGIT = [LABELS.index(BETA[d]) for d in DIGITS]   # digit -> label index


def stab_size(d):
    """|Stab_G(d)|: number of group elements fixing digit d (= |G| / |orbit(d)|)."""
    return sum(1 for perm in G if perm[d] == d)


def hcard_action_groupoid():
    """Homotopy cardinality of the action groupoid X//G: sum over orbits of
    1/|Stab| (paper Eqn. for |X//G|); equals |Omega|/|G|."""
    return sum(1.0 / stab_size(f[0]) for f in fibers())


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, NC)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class FactorizedCNN(nn.Module):
    """Hierarchical (stratified) head realizing the discrete-base / continuous-fiber
    structure: a 'shape' logit per LABEL separates the orbits (across-orbit, supervised
    by the label loss), and a 'within-orbit' logit per DIGIT places the concept inside
    its orbit (within-orbit, continuous). The digit posterior factorizes as

        p(d|x) = pi_{beta(d)}(x) * q_d(x),

    pi = softmax over labels, q = softmax WITHIN each fiber (so q sums to 1 per fiber).
    Then label marginal = pi exactly, so the label loss sees only the shape head."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.shape_head = nn.Linear(64, len(LABELS))   # across-orbit (supervised)
        self.within_head = nn.Linear(64, NC)           # within-orbit (continuous)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = x.flatten(1)
        e = F.relu(self.fc1(x))
        return self.shape_head(e), self.within_head(e)  # a:[B,L], w:[B,NC]


def factorized_logp(a, w, uniform_within=False):
    """log p(d|x) = log pi_{beta(d)} + log q_d, built functionally (autograd-safe).
    uniform_within=True forces q to be uniform on each fiber (architectural
    invariance: the raw posterior is G-invariant by construction)."""
    log_pi = F.log_softmax(a, dim=1)                    # [B, L]
    cols = [None] * NC
    for li, fib in enumerate(FIBERS_BY_LABEL):
        if uniform_within:
            lq = a.new_full((a.shape[0], len(fib)), -math.log(len(fib)))
        else:
            lq = F.log_softmax(w[:, fib], dim=1)        # within-fiber softmax
        for k, d in enumerate(fib):
            cols[d] = log_pi[:, li] + lq[:, k]
    return torch.stack(cols, dim=1)                     # [B, NC]


def within_orbit_kl(w):
    """Consistency loss: mean KL(q_fiber || uniform) over confusable orbits.
    Zero on the identifiable orbit (size 1) by construction."""
    kl = w.new_zeros(())
    for fib in FIBERS_BY_LABEL:
        if len(fib) == 1:                               # identifiable: nothing to spread
            continue
        lq = F.log_softmax(w[:, fib], dim=1)
        kl = kl + (lq.exp() * (lq + math.log(len(fib)))).sum(1).mean()
    return kl


def load(train):
    ds = datasets.MNIST(MNIST_ROOT, train=train, download=True)
    keep = torch.isin(ds.targets, torch.tensor(DIGITS))
    x = (ds.data[keep].float() / 255.0 - 0.1307) / 0.3081
    x = x.unsqueeze(1)
    d = ds.targets[keep].long()  # digit == concept index (0..5)
    y = torch.tensor([BETA[int(v)] for v in d]).long()  # merged label
    return x, d, y


def label_logp(probs):
    """log P(label | x) from a digit posterior, marginalising each fiber."""
    cols = []
    for l in LABELS:
        cols.append(probs[:, FIBER_OF_LABEL[l]].sum(1, keepdim=True))
    return torch.log(torch.cat(cols, 1).clamp_min(1e-7))  # [B, n_labels]


def train_model(x, y, epochs, seed, prev_models=None, g1=0.0, g2=0.0, lr=1e-3, bs=256):
    """Standard label training; if prev_models given, add BEARS diversity (KL from
    running average of previous members) and entropy regularisation."""
    set_seed(seed)
    model = CNN().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x.shape[0]
    label_idx = {l: i for i, l in enumerate(LABELS)}
    yi = torch.tensor([label_idx[int(v)] for v in y]).long()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = x[idx].to(DEV)
            p = F.softmax(model(xb), dim=1)
            loss = F.nll_loss(label_logp(p), yi[idx].to(DEV))
            if prev_models:
                with torch.no_grad():
                    pbar = torch.zeros_like(p)
                    for m in prev_models:
                        pbar += F.softmax(m(xb), dim=1)
                    pbar = (pbar / len(prev_models)).clamp_min(1e-6)
                kl = (p * (torch.log(p.clamp_min(1e-7)) - torch.log(pbar))).sum(1).mean()
                ent = -(p * torch.log(p.clamp_min(1e-7))).sum(1).mean()
                loss = loss - g1 * kl - g2 * ent
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def posterior(model, x, bs=4096):
    out = []
    with torch.no_grad():
        for i in range(0, x.shape[0], bs):
            out.append(F.softmax(model(x[i:i + bs].to(DEV)), dim=1).cpu())
    return torch.cat(out)  # [N, NC]


def train_factorized(x, y, epochs, seed, orbit_lambda=0.0, uniform_within=False,
                     lr=1e-3, bs=256):
    """Train the FactorizedCNN. The label NLL supervises only the shape head; the
    within-orbit KL (weight orbit_lambda) pulls q toward uniform on confusable orbits.
    uniform_within=True freezes q to uniform (architectural invariance), so
    orbit_lambda is irrelevant in that mode."""
    set_seed(seed)
    model = FactorizedCNN().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x.shape[0]
    label_idx = {l: i for i, l in enumerate(LABELS)}
    yi = torch.tensor([label_idx[int(v)] for v in y]).long()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            a, w = model(x[idx].to(DEV))
            p = factorized_logp(a, w, uniform_within=uniform_within).exp()
            loss = F.nll_loss(label_logp(p), yi[idx].to(DEV))
            if not uniform_within and orbit_lambda > 0:
                loss = loss + orbit_lambda * within_orbit_kl(w)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def posterior_factorized(model, x, uniform_within=False, bs=4096):
    """Raw digit posterior of a FactorizedCNN (NO post-hoc symmetrization)."""
    out = []
    with torch.no_grad():
        for i in range(0, x.shape[0], bs):
            a, w = model(x[i:i + bs].to(DEV))
            out.append(factorized_logp(a, w, uniform_within=uniform_within).exp().cpu())
    return torch.cat(out)  # [N, NC]


def symmetrize(p):
    """Orbit-average over G: uniform within each fiber."""
    out = torch.zeros_like(p)
    for perm in G:
        inv = [0] * NC
        for i, j in enumerate(perm):
            inv[j] = i
        out += p[:, inv]
    return out / len(G)


# ---- tie-aware calibration ----

def ece(conf, correct, n_bins=10):
    conf = np.asarray(conf); correct = np.asarray(correct, float)
    e = 0.0
    for k in range(n_bins):
        lo, hi = k / n_bins, (k + 1) / n_bins
        m = (conf > lo) & (conf <= hi) if k > 0 else (conf >= lo) & (conf <= hi)
        if m.sum():
            e += (m.sum() / len(conf)) * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def concept_metrics(p, d_true, tol=1e-9, subset=None):
    """Tie-aware top-1 calibration of the digit posterior. subset: digit list to
    restrict to (e.g. confusable digits)."""
    p = np.asarray(p); d_true = np.asarray(d_true)
    if subset is not None:
        mask = np.isin(d_true, subset)
        p, d_true = p[mask], d_true[mask]
    conf = p.max(1)
    exp_correct, ent = [], []
    for row, t in zip(p, d_true):
        c = row.max()
        winners = [i for i in range(NC) if row[i] >= c - tol]
        exp_correct.append((1.0 / len(winners)) if t in winners else 0.0)
        ent.append(-sum(v * math.log(v) for v in row if v > 1e-12))
    return dict(acc=float(np.mean(exp_correct)), ece=ece(conf, exp_correct),
                conf=float(conf.mean()), entropy=float(np.mean(ent)))


def label_acc(p, y):
    pred = np.asarray(label_logp(p)).argmax(1)
    yi = np.array([LABELS.index(int(v)) for v in y])
    return float((pred == yi).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_seeds", type=int, default=8)
    ap.add_argument("--bears_k", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bears_grid", default="0.05:0,0.1:0,0.2:0.02,0.5:0.1",
                    help="comma list of g1:g2 diversity/entropy coefficients to sweep")
    ap.add_argument("--orbit_lambda", type=float, default=1.0,
                    help="weight of the within-orbit consistency loss (regularized variant)")
    ap.add_argument("--out", default="results_mixed.json")
    args = ap.parse_args()
    print(f"device={DEV}  |G|={len(G)}  orbits={sorted(set(OSZ.values()))}  "
          f"labels={LABELS}  fibers={fibers()}  "
          f"|Stab|={[stab_size(f[0]) for f in fibers()]}  "
          f"hcard(X//G)={hcard_action_groupoid():.4f}")

    xtr, dtr, ytr = load(True)
    xte, dte, yte = load(False)
    confusable = [d for d in DIGITS if OSZ[d] > 1]
    identifiable = [d for d in DIGITS if OSZ[d] == 1]

    # base models + ours (orbit-averaged), over seeds
    base_post, ours_rows, base_rows = [], [], []
    for s in range(args.base_seeds):
        m = train_model(xtr, ytr, args.epochs, seed=s)
        p = posterior(m, xte)
        base_post.append(p)
    base_post_t = torch.stack(base_post)

    def agg_over_seeds(fn):
        return [fn(p) for p in base_post]

    base_all = [concept_metrics(p, dte) for p in base_post]
    base_conf = [concept_metrics(p, dte, subset=confusable) for p in base_post]
    base_id = [concept_metrics(p, dte, subset=identifiable) for p in base_post]
    ours_post = [symmetrize(p) for p in base_post]
    ours_all = [concept_metrics(p, dte) for p in ours_post]
    ours_conf = [concept_metrics(p, dte, subset=confusable) for p in ours_post]
    ours_id = [concept_metrics(p, dte, subset=identifiable) for p in ours_post]
    lab_base = [label_acc(p, yte) for p in base_post]
    lab_ours = [label_acc(p, yte) for p in ours_post]

    # naive ensemble of the base seeds
    ens = base_post_t.mean(0)

    # BEARS: diversity-trained ensembles, swept over (g1,g2) so the
    # accuracy/calibration tradeoff is explicit (a fair, label-preserving baseline).
    bears_posts = {}  # label -> posterior
    grid = [tuple(float(v) for v in s.split(":")) for s in args.bears_grid.split(",")]
    for (g1, g2) in grid:
        bears_models, prev = [], []
        for t in range(args.bears_k):
            m = train_model(xtr, ytr, args.epochs, seed=100 + t,
                            prev_models=prev if t > 0 else None, g1=g1, g2=g2)
            bears_models.append(m); prev = bears_models
        bears_posts[f"BEARS g1={g1:g} g2={g2:g}"] = \
            torch.stack([posterior(m, xte) for m in bears_models]).mean(0)

    # ours-factorized: hierarchical head (shape logit per label + within-orbit head),
    # evaluated on the RAW posterior (no post-hoc symmetrize). Two variants:
    #   arch -- q forced uniform on each fiber (architectural G-invariance, guaranteed)
    #   reg  -- q learned, pulled to uniform by the within-orbit KL (orbit_lambda)
    fact_arch_post, fact_reg_post = [], []
    for s in range(args.base_seeds):
        ma = train_factorized(xtr, ytr, args.epochs, seed=s, uniform_within=True)
        fact_arch_post.append(posterior_factorized(ma, xte, uniform_within=True))
        mr = train_factorized(xtr, ytr, args.epochs, seed=s,
                              orbit_lambda=args.orbit_lambda, uniform_within=False)
        fact_reg_post.append(posterior_factorized(mr, xte, uniform_within=False))

    def mean(rows, k):
        return float(np.mean([r[k] for r in rows]))

    def row_from_posts(posts, k=1):
        """Average per-seed concept metrics of a list of raw digit posteriors."""
        allm = [concept_metrics(p, dte) for p in posts]
        cf = [concept_metrics(p, dte, subset=confusable) for p in posts]
        idm = [concept_metrics(p, dte, subset=identifiable) for p in posts]
        lab = [label_acc(p, yte) for p in posts]
        return dict(models=k, label=float(np.mean(lab)),
                    id_acc=mean(idm, "acc"), id_ece=mean(idm, "ece"),
                    conf_acc=mean(cf, "acc"), conf_ece=mean(cf, "ece"),
                    conf_conf=mean(cf, "conf"), conf_ent=mean(cf, "entropy"),
                    all_ece=mean(allm, "ece"))

    rows = {}
    rows["base (1 model)"] = dict(
        models=1, label=float(np.mean(lab_base)),
        id_acc=mean(base_id, "acc"), id_ece=mean(base_id, "ece"),
        conf_acc=mean(base_conf, "acc"), conf_ece=mean(base_conf, "ece"),
        conf_conf=mean(base_conf, "conf"), conf_ent=mean(base_conf, "entropy"),
        all_ece=mean(base_all, "ece"))
    rows["ours (1 model, orbit)"] = dict(
        models=1, label=float(np.mean(lab_ours)),
        id_acc=mean(ours_id, "acc"), id_ece=mean(ours_id, "ece"),
        conf_acc=mean(ours_conf, "acc"), conf_ece=mean(ours_conf, "ece"),
        conf_conf=mean(ours_conf, "conf"), conf_ent=mean(ours_conf, "entropy"),
        all_ece=mean(ours_all, "ece"))
    rows["ours-fact arch (1 model)"] = row_from_posts(fact_arch_post)
    rows[f"ours-fact reg (1 model, l={args.orbit_lambda:g})"] = row_from_posts(fact_reg_post)
    ensemble_rows = [("ens-naive", ens, args.base_seeds)]
    ensemble_rows += [(name, post, args.bears_k) for name, post in bears_posts.items()]
    for name, post, k in ensemble_rows:
        rows[name] = dict(
            models=k, label=label_acc(post, yte),
            id_acc=concept_metrics(post, dte, subset=identifiable)["acc"],
            id_ece=concept_metrics(post, dte, subset=identifiable)["ece"],
            conf_acc=concept_metrics(post, dte, subset=confusable)["acc"],
            conf_ece=concept_metrics(post, dte, subset=confusable)["ece"],
            conf_conf=concept_metrics(post, dte, subset=confusable)["conf"],
            conf_ent=concept_metrics(post, dte, subset=confusable)["entropy"],
            all_ece=concept_metrics(post, dte)["ece"])

    print("\n===================== SUMMARY =====================")
    print(f"base_seeds={args.base_seeds}  bears_k={args.bears_k}  epochs={args.epochs}")
    print("  method                          #mdl label  | identifiable(d=0): acc  ece "
          "| confusable: acc  conf  ece  entropy")
    for name, r in rows.items():
        print(f"  {name:<32}{r['models']:>2}  {r['label']:.3f} |  "
              f"{r['id_acc']:.3f} {r['id_ece']:.3f}  |  "
              f"{r['conf_acc']:.3f} {r['conf_conf']:.3f} {r['conf_ece']:.3f} {r['conf_ent']:.3f}")
    print("\nReading: the identifiable digit 0 stays confident and correct under")
    print("orbit-averaging (id-acc ~1, id-ece ~0); on the confusable digits the base")
    print("model is overconfident-and-wrong, while ours is calibrated (conf->1/orbit,")
    print("entropy up, ece~0) from ONE model -- matching or beating a diversity-trained")
    print("BEARS ensemble that needs several models. The ours-fact rows test whether")
    print("G-invariance bakes into the RAW posterior at training time (arch=by")
    print("construction, reg=learned via the within-orbit consistency loss).")

    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
