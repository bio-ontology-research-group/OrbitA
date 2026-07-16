"""
Visual Latin-square (order n) NeSy task: RLOO vs OrbitA under a DENSE graded reward. Parameterized
by --n (default 4). Setup mirrors graph_train.py: concepts are n*n MNIST images (one per cell of an
n x n grid), each an image of a symbol in {0..n-1} (V=n); the shared CNN reads image -> V=n logits.

Graded reward (NOT binary full-validity, which is exponentially sparse and killed our Sudoku):
    r(w) = (# of the 2n groups {n rows + n cols} that are "all-different") / (2n)   in [0,1]
r is S_n value-relabeling invariant. Objective: maximize E_w[r(w)] by REINFORCE with a leave-one-out
baseline (RLOO, M=0) or the orbit-averaged score over M relabelings from S_n (OrbitA, M>0, uniform).

Grounding: reuses groupavg_rloo.py's CNN + the EXACT estimator primitives sample_worlds and _score
(the same S_V orbit-relabeling code graph_train.py uses); only reward and data-gen are new.

Data: n=4 enumerates all 576 order-4 Latin squares; n>=5 GENERATES random Latin squares (cyclic base
+ random row/col perms + symbol relabel -- all preserve the Latin property, reject-free).

Run: uv run python latin_train.py --n 5 --method orbita --K 16 --epochs 1000 --seeds 8
"""
import argparse, itertools, os, random
import numpy as np
import torch
import torch.nn.functional as F

from groupavg_rloo import CNN, load, set_seed, probs, DEV, sample_worlds, _score


def all_latin_squares(n=4):
    """Enumerate all order-n Latin squares by backtracking (used only for n=4: 576 squares)."""
    perms = [list(p) for p in itertools.permutations(range(n))]
    res = []

    def ok(rows, p):
        return all(all(p[c] != rows[r][c] for r in range(len(rows))) for c in range(n))

    def bt(rows):
        if len(rows) == n:
            res.append([x for r in rows for x in r]); return
        for p in perms:
            if ok(rows, p):
                bt(rows + [p])
    bt([])
    return torch.tensor(res, dtype=torch.long)


def random_latin_square(n, rng):
    """Random order-n Latin square: cyclic base L[i][j]=(i+j)%n, then random row/col perms + symbol
    relabel (all preserve the Latin property; reject-free). Returns flat [n*n] symbol list."""
    base = [[(i + j) % n for j in range(n)] for i in range(n)]
    rp = list(range(n)); rng.shuffle(rp)
    cp = list(range(n)); rng.shuffle(cp)
    sp = list(range(n)); rng.shuffle(sp)
    return [sp[base[rp[i]][cp[j]]] for i in range(n) for j in range(n)]


def latin_reward(w):                                     # w[...,n*n] in {0..n-1} -> r[...] in [0,1]
    ncell = w.shape[-1]; n = int(round(ncell ** 0.5))
    lead = w.shape[:-1]
    g = w.reshape(*lead, n, n)

    def alldiff(x):                                      # x[...,n] -> bool[...] (contains all n symbols)
        return (F.one_hot(x, n).sum(-2) == 1).all(-1)
    rows = alldiff(g).float().sum(-1)
    cols = alldiff(g.transpose(-1, -2)).float().sum(-1)
    return (rows + cols) / (2 * n)


def gen_latin_sets(ypool, n_sets, seed, n, enum=None):
    """Balanced sampling over Latin squares; each cell = random MNIST image of its symbol.
    n=4 samples from the enumerated set; n>=5 generates random squares. Returns (image indices, ones)."""
    rng = random.Random(seed)
    by_digit = [(ypool == d).nonzero().flatten() for d in range(n)]
    ncell = n * n
    idx = torch.zeros(n_sets, ncell, dtype=torch.long)
    for j in range(n_sets):
        sq = enum[rng.randrange(len(enum))].tolist() if enum is not None else random_latin_square(n, rng)
        for c in range(ncell):
            d = int(sq[c]); pool = by_digit[d]; idx[j, c] = pool[rng.randrange(len(pool))]
    return idx, torch.ones(n_sets, dtype=torch.long)


def reward_rloo_loss(p, K, M, reward_fn=latin_reward):
    """REINFORCE maximizing E_w[r(w)] with a leave-one-out baseline (M=0) or orbit-averaged score
    (M>0). Mirrors groupavg_rloo.rloo_loss's 'linear' advantage*score branch with a GRADED reward;
    reuses sample_worlds + _score (the exact S_V orbit code)."""
    w = sample_worlds(p, K)                               # [B,K,ncell]
    r = reward_fn(w)                                      # [B,K] graded reward
    score = _score(p, w, M)                               # [B,K] vanilla (M=0) or orbit-avg (M>0)
    b = (r.sum(1, keepdim=True) - r) / (K - 1)            # leave-one-out baseline
    adv = (r - b).detach()
    return -(adv * score).mean()


@torch.no_grad()
def eval_reward(model, imgs, idx, bs=512):
    model.eval(); tot = 0.0; nn = 0
    for i in range(0, len(idx), bs):
        p = probs(model, imgs[idx[i:i + bs]].to(DEV))
        tot += latin_reward(p.argmax(-1)).sum().item(); nn += p.shape[0]
    model.train(); return tot / nn


@torch.no_grad()
def save_preds(model, imgs, idx, tc, path, bs=512):
    CP = []
    for i in range(0, len(idx), bs):
        CP.append(probs(model, imgs[idx[i:i + bs]].to(DEV)).cpu().numpy().astype(np.float32))
    cp = np.concatenate(CP)
    rew = latin_reward(torch.tensor(cp).argmax(-1)).numpy()
    np.savez(path, concept_probs=cp, true_concepts=tc.numpy().astype(np.int64),
             pred_label=(rew >= 1.0).astype(np.int64), true_label=np.ones(len(idx), dtype=np.int64))


def run(method, K, M, epochs, seed, lr, bs, n, xtr, ytr, xte, yte, xval, yval, logf, n_sets, patience,
        outdir, tag, enum):
    set_seed(seed)
    tr_idx, _ = gen_latin_sets(ytr, n_sets, seed, n, enum)
    va_idx, _ = gen_latin_sets(yval, 4000, seed + 777, n, enum)
    te_idx, _ = gen_latin_sets(yte, 4000, 424242, n, enum)
    te_tc = yte[te_idx]                                   # true concepts = image digit labels
    model = CNN(V=n).to(DEV); opt = torch.optim.Adam(model.parameters(), lr=lr)
    open(logf, "w").close()
    best_val, best_test, since = -1.0, 0.0, 0
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n_sets)
        for i in range(0, n_sets, bs):
            b = tr_idx[perm[i:i + bs]]
            p = probs(model, xtr[b].to(DEV))
            loss = reward_rloo_loss(p, K, M)
            opt.zero_grad(); loss.backward(); opt.step()
        vr = eval_reward(model, xval, va_idx); te = eval_reward(model, xte, te_idx)
        with open(logf, "a") as f:
            f.write(f"epoch {ep}\tloss {float(loss):.4f}\tval_reward {vr:.4f}\ttest_reward {te:.4f}\n")
        if vr > best_val + 1e-4:
            best_val, best_test, since = vr, te, 0
            save_preds(model, xte, te_idx, te_tc, os.path.join(outdir, tag + "_preds.npz"))
        else:
            since += 1
        if since >= patience:
            break
    return best_val, best_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="Latin square order (V=n symbols, n*n cells)")
    ap.add_argument("--method", default="orbita", choices=["rloo", "orbita"])
    ap.add_argument("--K", type=int, default=16); ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1000); ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed", type=int, default=-1, help="single seed for Slurm arrays; -1 = loop --seeds")
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--n_sets", type=int, default=8000); ap.add_argument("--patience", type=int, default=120)
    ap.add_argument("--outdir", default="runs_latin")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    n = args.n
    M = 0 if args.method == "rloo" else args.M
    enum = all_latin_squares(n) if n == 4 else None       # enumerate only for n=4
    ntag = "" if n == 4 else str(n)                        # backward-compatible tag for n=4
    xtr, ytr = load(True); xte, yte = load(False)
    xval, yval = xtr[50000:], ytr[50000:]; xtr, ytr = xtr[:50000], ytr[:50000]
    print(f"LATIN n={n} V={n} ncell={n*n} method={args.method} M={M} K={args.K} device={DEV} "
          f"squares={'576(enum)' if enum is not None else 'random'}")
    accs = []
    for s in ([args.seed] if args.seed >= 0 else range(args.seeds)):
        tag = f"latin{ntag}_{args.method}_K{args.K}_seed{s}"
        logf = os.path.join(args.outdir, tag + ".log")
        bv, bt = run(args.method, args.K, M, args.epochs, s, args.lr, args.bs, n,
                     xtr, ytr, xte, yte, xval, yval, logf, args.n_sets, args.patience, args.outdir, tag, enum)
        accs.append(bt); print(f"  seed{s} test_reward@bestval {bt:.4f} (val {bv:.4f})", flush=True)
    print(f"== {args.method} n={n} K={args.K}: test_reward {np.mean(accs):.4f}+-{np.std(accs):.4f} ==")


if __name__ == "__main__":
    main()
