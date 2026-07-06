"""
Multi-task SCREEN for the orbit-averaging condition.

The theory (OrbitRB.lean, paper Sec. Theory) says orbit-averaging helps iff the sampled score has
large WITHIN-ORBIT variance, which we read off cheaply as a LOW vanilla cosine-to-exact-gradient.
This script measures that cosine for several S_V-symmetric tasks so we can PREDICT (then confirm with a
full escape run) whether orbit-averaging will help — without a full sweep per task.

Tasks (all invariant under S_V value-relabeling; reward = task label matches):
  hasrep      : y=1 iff two of the n digits are equal            (Tier-1 #1, known to benefit at large V)
  ge3distinct : y=1 iff the n digits show >= 3 distinct values   (Tier-1 #2, new; predict via cosine)
Reuses CNN / sampling / RLOO / exact-DP machinery from groupavg_rloo.

Run: uv run python spectrum_tasks.py --task ge3distinct --V 8 --n 4 --epochs 4 --seeds 3
"""
import argparse, os, time
import numpy as np
import torch
import torch.nn.functional as F

from groupavg_rloo import (CNN, dp_tables, p_all_distinct, load, make_sets, sample_worlds,
                           world_logq, probs, _flatgrad, set_seed, DEV, NC)


# ---- world labels (bool per sampled world) ----
def has_rep(w):                                          # w[...,n] -> bool
    n = w.shape[-1]
    return (w.unsqueeze(-1) == w.unsqueeze(-2)).sum(-1).sum(-1) > n


def num_distinct(w):                                     # w[...,n] -> int count of distinct values
    n = w.shape[-1]
    eq = w.unsqueeze(-1) == w.unsqueeze(-2)              # [...,n,n]
    earlier = torch.tril(torch.ones(n, n, device=w.device), -1).bool()  # j<i
    has_earlier = (eq & earlier).any(-1)                 # [...,i] some j<i equal
    return (~has_earlier).sum(-1)


# ---- exact P(label=1), differentiable, by subset DP over the used-value set ----
def p_distinct_dist(p):                                  # p[B,n,V] -> [B, n+1]  P(#distinct=j)
    B, n, V = p.shape
    TGT, SRC = dp_tables(V)
    bits = p.new_zeros(V, 1 << V)
    for v in range(V):
        bits[v, TGT[v].to(p.device)] = 1.0               # bits[v,S]=1 iff v in S
    dp = p.new_zeros(B, 1 << V); dp[:, 0] = 1.0
    for t in range(n):
        pt = p[:, t]                                     # [B,V]
        mass = pt @ bits                                 # [B,2^V]  sum_{v in S} pt[v]
        nd = dp * mass                                   # repeat: stay in S
        for v in range(V):
            nd[:, TGT[v].to(p.device)] = nd[:, TGT[v].to(p.device)] + \
                dp[:, SRC[v].to(p.device)] * pt[:, v:v + 1]   # new value v completes S
        dp = nd
    pop = torch.tensor([bin(S).count("1") for S in range(1 << V)], device=p.device)
    out = p.new_zeros(B, n + 1)
    for j in range(n + 1):
        out[:, j] = dp[:, (pop == j)].sum(1)
    return out


TASKS = {
    # world_label(w)->bool ;  exact_p1(p)->P(label=1) [B]   (V-independent, closed-form DP)
    "hasrep":      (lambda w: has_rep(w),
                    lambda p: 1.0 - p_all_distinct(p)),
    "ge3distinct": (lambda w: num_distinct(w) >= 3,
                    lambda p: p_distinct_dist(p)[:, 3:].sum(1)),
    "allsame":     (lambda w: num_distinct(w) == 1,
                    lambda p: p_distinct_dist(p)[:, 1]),
}

# ---- general brute-force exact P(label=1) by enumerating all V^n worlds (n small) ----
_WCACHE = {}
def enumerate_worlds(n, V, device):
    key = (n, V)
    if key not in _WCACHE:
        grids = torch.meshgrid(*[torch.arange(V) for _ in range(n)], indexing="ij")
        _WCACHE[key] = torch.stack([g.reshape(-1) for g in grids], -1)   # [V^n, n]
    return _WCACHE[key].to(device)


def exact_p1_brute(p, world_label):                      # p[B,n,V] -> [B] P(label=1)
    B, n, V = p.shape
    worlds = enumerate_worlds(n, V, p.device)            # [W,n]
    lab = world_label(worlds).float()                    # [W]
    idx = worlds.t().unsqueeze(0).expand(B, n, worlds.shape[0])   # [B,n,W]
    pw = torch.gather(p, 2, idx).prod(1)                 # [B,W] P(world)
    return (pw * lab.unsqueeze(0)).sum(1)


EDGES_4CYCLE = [(0, 1), (1, 2), (2, 3), (3, 0)]          # a fixed 4-node graph
def proper_coloring(w, edges=EDGES_4CYCLE):              # w[...,n] -> bool (no edge monochromatic)
    ok = torch.ones(w.shape[:-1], dtype=torch.bool, device=w.device)
    for (i, j) in edges:
        ok = ok & (w[..., i] != w[..., j])
    return ok


def get_task(name, n, V):
    """Return (world_label, exact_p1). V-dependent tasks use the brute-force exact P."""
    if name in TASKS:
        return TASKS[name]
    if name == "coloring":                               # Tier-2: S_k color symmetry, edge-structured reward
        wl = proper_coloring
        return wl, (lambda p: exact_p1_brute(p, wl))
    if name == "sumge":                                  # Tier-3: sum >= median; NOT S_V-invariant, vanilla should work
        thr = round(n * (V - 1) / 2)
        wl = lambda w: w.sum(-1) >= thr
        return wl, (lambda p: exact_p1_brute(p, wl))
    raise ValueError(name)


def rloo_loss(p, y, world_label, K, M=0):
    w = sample_worlds(p, K)                              # [B,K,n]
    r = (world_label(w).long() == y[:, None]).float()
    b = (r.sum(1, keepdim=True) - r) / (K - 1)
    adv = (r - b).detach()
    if M == 0:
        score = world_logq(p, w)
    else:                                                # orbit-averaged over S_V (for later full runs)
        from groupavg_rloo import world_logq_multi
        dev = w.device; V = p.shape[-1]
        perms = torch.stack([torch.randperm(V, device=dev) for _ in range(M)]); perms[0] = torch.arange(V, device=dev)
        wr = perms[:, w].permute(1, 2, 0, 3).contiguous()
        logq_r = world_logq_multi(p, wr)
        wts = torch.softmax(logq_r.detach(), dim=-1)
        score = (wts * logq_r).sum(-1)
    return -(adv * score).mean()


def exact_grad(model, imgs, y, exact_p1):
    model.zero_grad(set_to_none=True)
    p = probs(model, imgs)
    P1 = exact_p1(p).clamp(1e-6, 1 - 1e-6)
    Pc = torch.where(y.bool(), P1, 1 - P1)
    (-Pc.mean()).backward()
    g = _flatgrad(model); model.zero_grad(set_to_none=True); return g


def cos_to_exact(model, imgs, y, world_label, exact_p1, K, T=12):
    gex = exact_grad(model, imgs, y, exact_p1); gexn = gex / gex.norm().clamp_min(1e-12)
    draws = []
    for _ in range(T):
        model.zero_grad(set_to_none=True)
        rloo_loss(probs(model, imgs), y, world_label, K, 0).backward()
        draws.append(_flatgrad(model))
    model.zero_grad(set_to_none=True)
    mg = torch.stack(draws).mean(0)
    return float(torch.dot(mg / mg.norm().clamp_min(1e-12), gexn))


def sets_labels(y, idx, world_label):
    # label each sampled set of digit-indices by the task
    return world_label(y[idx]).long()


def make_idx(yt, V, n, n_sets, seed):
    g = torch.Generator().manual_seed(seed)
    pool = torch.cat([(yt == d).nonzero().flatten() for d in range(V)])
    return pool[torch.randint(0, len(pool), (n_sets, n), generator=g)]


def make_idx_balanced(yt, V, n, n_sets, seed, world_label, mult=24):
    """~50/50 sets by label, so majority-prediction scores 0.5 (not the skewed base rate)."""
    g = torch.Generator().manual_seed(seed)
    pool = torch.cat([(yt == d).nonzero().flatten() for d in range(V)])
    cand = pool[torch.randint(0, len(pool), (n_sets * mult, n), generator=g)]
    lab = world_label(yt[cand]).long()
    pos, neg = cand[lab == 1], cand[lab == 0]
    k = min(len(pos), len(neg), n_sets // 2)
    idx = torch.cat([pos[:k], neg[:k]])
    return idx[torch.randperm(len(idx), generator=g)]


def eval_acc(model, x, idx, lab, exact_p1, bs=256):
    model.eval(); correct = tot = 0
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            p = probs(model, x[idx[i:i + bs]].to(DEV))
            pred = (exact_p1(p) > 0.5).long().cpu()
            correct += (pred == lab[i:i + bs]).sum().item(); tot += len(pred)
    return correct / tot


def train_one(x, yt, idx, lab, tidx, tlab, world_label, exact_p1, V, K, M, epochs, bs, lr,
              beta=0.0, anneal=False):
    model = CNN(V).to(DEV); opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        be = beta * (1 - ep / epochs) if anneal else beta
        model.train(); perm = torch.randperm(len(idx))
        for i in range(0, len(idx), bs):
            b = perm[i:i + bs]
            p = probs(model, x[idx[b]].to(DEV))
            loss = rloo_loss(p, lab[b].to(DEV), world_label, K, M)
            if beta > 0:                                 # entropy stabilizer: keep concept dist from
                H = -(p * p.clamp_min(1e-9).log()).sum(-1).mean()  # collapsing before it can commit clean
                loss = loss - be * H
            opt.zero_grad(); loss.backward(); opt.step()
    return eval_acc(model, x, tidx, tlab, exact_p1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="ge3distinct", choices=list(TASKS) + ["coloring", "sumge"])
    ap.add_argument("--mode", default="screen", choices=["screen", "escape"])
    ap.add_argument("--V", type=int, default=8); ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--K", type=int, default=64); ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--n_sets", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--thr", type=float, default=0.9)
    ap.add_argument("--beta", type=float, default=0.0); ap.add_argument("--anneal", action="store_true")
    args = ap.parse_args()
    world_label, exact_p1 = get_task(args.task, args.n, args.V)
    x, yt = load(True)

    if args.mode == "escape":
        # vanilla (M=0) vs orbit (M>0); escape = balanced-acc > thr over seeds. Only valid for
        # S_V-invariant tasks. Balanced sets so majority-prediction scores 0.5, not the base rate.
        tidx = make_idx_balanced(yt, args.V, args.n, 4000, 9999, world_label); tlab = world_label(yt[tidx]).long()
        print(f"ESCAPE task={args.task} V={args.V} n={args.n} seeds={args.seeds} thr={args.thr} "
              f"test_label_rate={float(tlab.float().mean()):.2f} (balanced)")
        for name, M in [("vanilla", 0), ("orbit", args.M)]:
            accs = []
            for seed in range(args.seeds):
                set_seed(seed)
                idx = make_idx_balanced(yt, args.V, args.n, args.n_sets, seed, world_label)
                lab = world_label(yt[idx]).long()
                acc = train_one(x, yt, idx, lab, tidx, tlab, world_label, exact_p1,
                                args.V, args.K, M, args.epochs, args.bs, args.lr, args.beta, args.anneal)
                accs.append(acc); print(f"  {name} seed{seed} acc {acc:.3f}", flush=True)
            esc = sum(a > args.thr for a in accs) / len(accs)
            print(f"== {name}: escape {esc*100:.0f}%  mean_acc {np.mean(accs):.3f} ==", flush=True)
        return

    print(f"SCREEN task={args.task} V={args.V} n={args.n} device={DEV}")
    for seed in range(args.seeds):
        set_seed(seed)
        idx = make_idx(yt, args.V, args.n, args.n_sets, seed); lab = world_label(yt[idx]).long()
        model = CNN(args.V).to(DEV); opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        for ep in range(args.epochs):
            model.train(); perm = torch.randperm(args.n_sets)
            for i in range(0, args.n_sets, args.bs):
                b = perm[i:i + args.bs]; imgs = x[idx[b]].to(DEV); yb = lab[b].to(DEV)
                loss = rloo_loss(probs(model, imgs), yb, world_label, args.K, 0)
                opt.zero_grad(); loss.backward(); opt.step()
            fb = perm[:args.bs]
            cos = cos_to_exact(model, x[idx[fb]].to(DEV), lab[fb].to(DEV), world_label, exact_p1, args.K)
            print(f"  seed{seed} ep{ep} cos_to_exact {cos:.3f} label_rate {float(lab.float().mean()):.2f}")


if __name__ == "__main__":
    main()
