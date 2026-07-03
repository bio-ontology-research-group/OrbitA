"""
Single-card reasoning shortcuts on real playing-card images (Phase A).

Task. One playing-card image (JackFurby/playing-cards `single` subset, 52 classes:
rank x suit). The perception predicts the card; supervision is only the card's
VALUE under a value map (the "knowledge"):

  prodsum:  value = rank_value * suit_mult,  suits C,D,H,S -> {1,2,3,4}
            -> MANY-TO-ONE: cards sharing a product are interchangeable (orbits).
            A reasoning shortcut: commit to one card within a value-class.
  sum:      value = rank_value + suit_off,   suits C,D,H,S -> {0,13,26,39}
            -> INJECTIVE: every card has a unique value (identifiable). Control.

rank_value: 2..10, J=11, Q=12, K=13, A=14. Orbits = value-classes (fibers of the
value map); identifiable cards have orbit size 1, confusable cards orbit size > 1.

This is `rs_mixed` with real cards: the value map is the merging knowledge, the
value-classes are the orbits. Orbit-averaging = uniform within each value-class.

Methods (all read the card posterior; new rows use the RAW posterior):
  base               one CNN, p(card|x)
  ours-orbit         base orbit-averaged at inference (uniform within value-class)
                     -- the hott-nesy paper's method, as a baseline
  ours-fact arch     factorized head, within-orbit q uniform BY CONSTRUCTION
  ours-fact reg      factorized head, q learned + within-orbit KL (orbit_lambda)

Run:  uv run rs_cards.py --value_map prodsum --seeds 3 --epochs 8 --out results_cards.json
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

CARDS_ROOT = os.environ.get("CARDS_ROOT", os.path.expanduser("~/.cache/hott-nesy/cards-kaggle"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NC = 52  # rank-major, suit order C,D,H,S: class = rank_idx*4 + suit_idx
RES = 96


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ---- value map / orbit structure (set by setup_value_map) ----

RANK_WORDS = {"ace": 14, "king": 13, "queen": 12, "jack": 11, "ten": 10, "nine": 9,
              "eight": 8, "seven": 7, "six": 6, "five": 5, "four": 4, "three": 3, "two": 2}
SUITS = ["clubs", "diamonds", "hearts", "spades"]   # suit_idx 0..3 -> mult {1,2,3,4}


def build_cards():
    """52 card folder names (joker dropped, sorted) and parsed rank_value / suit_idx.
    Card index = position in the sorted list."""
    names = sorted(n for n in os.listdir(os.path.join(CARDS_ROOT, "train"))
                   if n.lower() != "joker")
    rank_val = [RANK_WORDS[n.split()[0]] for n in names]
    suit_idx = [SUITS.index(n.split()[-1]) for n in names]
    return names, rank_val, suit_idx


def value_of(c, kind):
    rank_value, suit_idx = RANK_VAL[c], SUIT_IDX[c]
    if kind == "prodsum":
        return rank_value * (suit_idx + 1)         # suits -> {1,2,3,4}
    return rank_value + suit_idx * 13              # suits -> {0,13,26,39}


def setup_value_map(kind):
    global VALMAP, CARD_NAMES, RANK_VAL, SUIT_IDX
    global VAL, LABELS, FIBER_OF_LABEL, FIBERS_BY_LABEL, LABEL_OF_CARD, OSZ
    VALMAP = kind
    CARD_NAMES, RANK_VAL, SUIT_IDX = build_cards()
    assert len(CARD_NAMES) == NC, f"expected {NC} cards, got {len(CARD_NAMES)}"
    VAL = [value_of(c, kind) for c in range(NC)]
    LABELS = sorted(set(VAL))
    FIBER_OF_LABEL = {l: [c for c in range(NC) if VAL[c] == l] for l in LABELS}
    FIBERS_BY_LABEL = [FIBER_OF_LABEL[l] for l in LABELS]
    LABEL_OF_CARD = [LABELS.index(VAL[c]) for c in range(NC)]
    OSZ = {c: len(FIBER_OF_LABEL[VAL[c]]) for c in range(NC)}


# ---- data ----

def load_split(split):
    """Resized uint8 images [N,3,RES,RES] and card labels [N], cached to disk.
    Reads CARDS_ROOT/<split>/<'rank of suit'>/*.jpg (joker skipped)."""
    cache = os.path.join(CARDS_ROOT, f"_cache_{split}_{RES}.pt")
    if os.path.exists(cache):
        d = torch.load(cache)
        return d["x"], d["y"]
    from PIL import Image
    name_to_idx = {n: i for i, n in enumerate(CARD_NAMES)}
    paths, labels = [], []
    sdir = os.path.join(CARDS_ROOT, split)
    for n in sorted(os.listdir(sdir)):
        if n not in name_to_idx:           # skip joker
            continue
        cdir = os.path.join(sdir, n)
        for fn in sorted(os.listdir(cdir)):
            paths.append(os.path.join(cdir, fn)); labels.append(name_to_idx[n])
    x = torch.empty((len(paths), 3, RES, RES), dtype=torch.uint8)
    y = torch.tensor(labels, dtype=torch.long)
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB").resize((RES, RES))
        x[i] = torch.from_numpy(np.asarray(im)).permute(2, 0, 1)
    torch.save({"x": x, "y": y}, cache)
    return x, y


def norm(xb):
    """uint8 [B,3,H,W] -> normalized float on device."""
    return ((xb.float() / 255.0) - 0.5) / 0.5


# ---- models ----

class CardCNN(nn.Module):
    def __init__(self, nout=NC):
        super().__init__()
        self.c1 = nn.Conv2d(3, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.c3 = nn.Conv2d(64, 128, 3, padding=1)
        self.fc1 = nn.Linear(128 * (RES // 8) * (RES // 8), 256)
        self.head = nn.Linear(256, nout)

    def feats(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = F.max_pool2d(F.relu(self.c3(x)), 2)
        return F.relu(self.fc1(x.flatten(1)))

    def forward(self, x):
        return self.head(self.feats(x))


class FactorizedCardCNN(CardCNN):
    """shape logit per value (orbit, supervised) + within-orbit logit per card."""
    def __init__(self):
        super().__init__(nout=NC)
        self.shape_head = nn.Linear(256, len(LABELS))
        self.within_head = nn.Linear(256, NC)

    def forward(self, x):
        e = self.feats(x)
        return self.shape_head(e), self.within_head(e)  # a:[B,L], w:[B,NC]


def factorized_logp(a, w, uniform_within=False):
    log_pi = F.log_softmax(a, dim=1)
    cols = [None] * NC
    for li, fib in enumerate(FIBERS_BY_LABEL):
        if uniform_within:
            lq = a.new_full((a.shape[0], len(fib)), -math.log(len(fib)))
        else:
            lq = F.log_softmax(w[:, fib], dim=1)
        for k, c in enumerate(fib):
            cols[c] = log_pi[:, li] + lq[:, k]
    return torch.stack(cols, dim=1)


def within_orbit_kl(w):
    kl = w.new_zeros(())
    for fib in FIBERS_BY_LABEL:
        if len(fib) == 1:
            continue
        lq = F.log_softmax(w[:, fib], dim=1)
        kl = kl + (lq.exp() * (lq + math.log(len(fib)))).sum(1).mean()
    return kl


def symmetrize(p):
    """Orbit-average = replace each value-class by its mean (|G|-independent)."""
    out = p.clone()
    for fib in FIBERS_BY_LABEL:
        if len(fib) > 1:
            out[:, fib] = p[:, fib].mean(1, keepdim=True)
    return out


def label_logp(probs):
    cols = [probs[:, fib].sum(1, keepdim=True) for fib in FIBERS_BY_LABEL]
    return torch.log(torch.cat(cols, 1).clamp_min(1e-7))


# ---- training ----

def _value_idx(y):
    return torch.tensor([LABEL_OF_CARD[int(c)] for c in y]).long()


def train_base(x, y, epochs, seed, prev_models=None, g1=0.0, g2=0.0, lr=1e-3, bs=128):
    """Standard value training; if prev_models given, add BEARS diversity (KL from the
    running average of previous members) and entropy regularisation (Marconato 2024)."""
    set_seed(seed)
    model = CardCNN().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    vi = _value_idx(y)
    n = x.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = norm(x[idx].to(DEV))
            p = F.softmax(model(xb), dim=1)
            loss = F.nll_loss(label_logp(p), vi[idx].to(DEV))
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


def train_factorized(x, y, epochs, seed, orbit_lambda=0.0, uniform_within=False, lr=1e-3, bs=128):
    set_seed(seed)
    model = FactorizedCardCNN().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    vi = _value_idx(y)
    n = x.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            a, w = model(norm(x[idx].to(DEV)))
            p = factorized_logp(a, w, uniform_within=uniform_within).exp()
            loss = F.nll_loss(label_logp(p), vi[idx].to(DEV))
            if not uniform_within and orbit_lambda > 0:
                loss = loss + orbit_lambda * within_orbit_kl(w)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def posterior(model, x, bs=1024):
    out = []
    with torch.no_grad():
        for i in range(0, x.shape[0], bs):
            out.append(F.softmax(model(norm(x[i:i + bs].to(DEV))), dim=1).cpu())
    return torch.cat(out)


def posterior_factorized(model, x, uniform_within=False, bs=1024):
    out = []
    with torch.no_grad():
        for i in range(0, x.shape[0], bs):
            a, w = model(norm(x[i:i + bs].to(DEV)))
            out.append(factorized_logp(a, w, uniform_within=uniform_within).exp().cpu())
    return torch.cat(out)


# ---- metrics (tie-aware, as in rs_mixed) ----

def ece(conf, correct, n_bins=10):
    conf = np.asarray(conf); correct = np.asarray(correct, float)
    e = 0.0
    for k in range(n_bins):
        lo, hi = k / n_bins, (k + 1) / n_bins
        m = (conf > lo) & (conf <= hi) if k > 0 else (conf >= lo) & (conf <= hi)
        if m.sum():
            e += (m.sum() / len(conf)) * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def concept_metrics(p, c_true, tol=1e-9, subset=None):
    p = np.asarray(p); c_true = np.asarray(c_true)
    if subset is not None:
        mask = np.isin(c_true, subset)
        p, c_true = p[mask], c_true[mask]
    conf = p.max(1)
    exp_correct, ent = [], []
    for row, t in zip(p, c_true):
        c = row.max()
        winners = [i for i in range(NC) if row[i] >= c - tol]
        exp_correct.append((1.0 / len(winners)) if t in winners else 0.0)
        ent.append(-sum(v * math.log(v) for v in row if v > 1e-12))
    return dict(acc=float(np.mean(exp_correct)), ece=ece(conf, exp_correct),
                conf=float(conf.mean()), entropy=float(np.mean(ent)))


def label_acc(p, y):
    pred = np.asarray(label_logp(p)).argmax(1)
    yi = np.array([LABEL_OF_CARD[int(c)] for c in y])
    return float((pred == yi).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--value_map", choices=["prodsum", "sum"], default="prodsum")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--res", type=int, default=96)
    ap.add_argument("--orbit_lambda", type=float, default=1.0)
    ap.add_argument("--bears_k", type=int, default=0,
                    help="BEARS diversity-ensemble size (0 = skip; pointless for sum)")
    ap.add_argument("--bears_grid", default="0.1:0,0.5:0.1",
                    help="comma list of g1:g2 diversity/entropy coefficients to sweep")
    ap.add_argument("--out", default="results_cards.json")
    args = ap.parse_args()

    global RES
    RES = args.res
    setup_value_map(args.value_map)
    sizes = sorted(set(OSZ.values()))
    n_id = sum(1 for c in range(NC) if OSZ[c] == 1)
    print(f"device={DEV}  value_map={VALMAP}  #cards={NC}  #values(labels)={len(LABELS)}  "
          f"orbit_sizes={sizes}  #identifiable={n_id}  #confusable={NC - n_id}  res={RES}")

    xtr, ytr = load_split("train")
    xv, yv = load_split("valid")
    xt, yt = load_split("test")
    xte, yte = torch.cat([xv, xt]), torch.cat([yv, yt])   # eval = valid + test
    print(f"train={len(ytr)}  eval(valid+test)={len(yte)}")
    confusable = [c for c in range(NC) if OSZ[c] > 1]
    identifiable = [c for c in range(NC) if OSZ[c] == 1]

    base_post = [posterior(train_base(xtr, ytr, args.epochs, s), xte) for s in range(args.seeds)]
    ours_post = [symmetrize(p) for p in base_post]
    arch_post = [posterior_factorized(train_factorized(xtr, ytr, args.epochs, s, uniform_within=True),
                                      xte, uniform_within=True) for s in range(args.seeds)]
    reg_post = [posterior_factorized(train_factorized(xtr, ytr, args.epochs, s,
                                     orbit_lambda=args.orbit_lambda, uniform_within=False),
                                     xte, uniform_within=False) for s in range(args.seeds)]

    def mean(rows, k):
        return float(np.mean([r[k] for r in rows]))

    def row_from_posts(posts):
        allm = [concept_metrics(p, yte) for p in posts]
        cf = [concept_metrics(p, yte, subset=confusable) for p in posts]
        idm = [concept_metrics(p, yte, subset=identifiable) for p in posts]
        lab = [label_acc(p, yte) for p in posts]
        return dict(label=float(np.mean(lab)),
                    id_acc=mean(idm, "acc"), id_ece=mean(idm, "ece"),
                    conf_acc=mean(cf, "acc"), conf_ece=mean(cf, "ece"),
                    conf_conf=mean(cf, "conf"), conf_ent=mean(cf, "entropy"),
                    all_ece=mean(allm, "ece"))

    rows = {
        "base": row_from_posts(base_post),
        "ours-orbit (inference)": row_from_posts(ours_post),
        "ours-fact arch": row_from_posts(arch_post),
        f"ours-fact reg (l={args.orbit_lambda:g})": row_from_posts(reg_post),
    }

    # BEARS: diversity-trained ensembles, averaged, evaluated on the raw posterior.
    if args.bears_k > 0:
        grid = [tuple(float(v) for v in s.split(":")) for s in args.bears_grid.split(",")]
        for (g1, g2) in grid:
            members, prev = [], []
            for t in range(args.bears_k):
                m = train_base(xtr, ytr, args.epochs, seed=100 + t,
                               prev_models=prev if t > 0 else None, g1=g1, g2=g2)
                members.append(m); prev = members
            post = torch.stack([posterior(m, xte) for m in members]).mean(0)
            rows[f"BEARS k={args.bears_k} g1={g1:g} g2={g2:g}"] = row_from_posts([post])

    print("\n===================== SUMMARY =====================")
    print(f"value_map={VALMAP}  seeds={args.seeds}  epochs={args.epochs}")
    print("  method                        label  | identifiable: acc  ece "
          "| confusable: acc  conf  ece  entropy")
    for name, r in rows.items():
        print(f"  {name:<28}{r['label']:.3f} |  {r['id_acc']:.3f} {r['id_ece']:.3f}  |  "
              f"{r['conf_acc']:.3f} {r['conf_conf']:.3f} {r['conf_ece']:.3f} {r['conf_ent']:.3f}")
    print("\nReading: on the confusable cards (prodsum value collisions) base is")
    print("overconfident-and-wrong (high conf, high conf-ece); ours-orbit and ours-fact")
    print("calibrate them (conf->1/orbit, entropy up, ece down) while leaving the")
    print("identifiable cards confident-and-correct. With value_map=sum all cards are")
    print("identifiable, so all methods should be confident-and-correct (control).")

    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
