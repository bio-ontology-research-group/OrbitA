"""P1.2 -- measure the r^2-weighted within-orbit variance of the score (Prop 2's named quantity)
and the removable-variance ratio W / Var[V], across the whole task suite, under controlled perception.

Prop 2: Var[V] - Var[O] = E_orbit[ r^2 * Var_within-orbit(s) ], with s = dlog q the score and r the
(orbit-invariant) reward. In logit coordinates s(w) = onehot(w) - p is closed form (= dlog q / dlogit),
so this needs NO backward pass and NO exact inference -- a Monte-Carlo estimate from the same samples
the estimator draws. We report, per task:
  W        = mean over sampled worlds of  r^2 * (q-weighted within-orbit variance of s)   [removable]
  Var_tot  = variance over sampled worlds of  r*s                                         [total]
  Var_btw  = variance over sampled worlds of  r*sbar_orbit  (the RB score)                [irreducible]
  ratio    = W / Var_tot   in [0,1]   -- the fraction of gradient variance orbit-averaging removes.
Law of total variance sanity check: Var_tot ~= W + Var_btw.

r = 1[reward_fn(w) == y] is the training reward (orbit-invariant; r^2 = r since r in {0,1}). Perception p
is set synthetically: mass `acc` on the ground-truth digit, the rest spread uniformly, swept over `acc`,
so the ratio reflects the task's symmetry structure, not any one method's training luck. Ground-truth
worlds come from the SAME balanced generators used in training (fed a synthetic label pool, so no MNIST).

Logs -> <out>/varratio.log ; raw per-(task,acc) arrays -> <out>/varratio.npz ; summary -> <out>/varratio.json.
Run on a remote machine. CPU-only, seconds per config.
"""
import os, sys, json, argparse, math
import numpy as np
import torch
import groupavg_rloo as ga
import graph_train as gt

DEV = torch.device("cpu")


def make_ypool(V, per=4000):
    """Synthetic label pool: `per` copies of each digit 0..V-1. Generators pick indices into this;
    the ground-truth world is ypool[idx], i.e. the node-ids themselves -- no MNIST needed."""
    return torch.arange(V).repeat_interleave(per)


def perception_from_truth(world, V, acc, sharpness=False):
    """world [N,n] node-ids -> p [N,n,V] with mass `acc` on the true id, (1-acc)/(V-1) elsewhere.
    sharpness=True reads `acc` as a V-normalized sharpness t in [0,1]: acc = 1/V + t*(1 - 1/V), so
    t=0 is uniform (chance) and t=1 is a delta, independent of V -- the correct axis for cross-V
    comparison (a fixed absolute acc is much sharper relative to chance at large V)."""
    N, n = world.shape
    if sharpness:
        acc = 1.0 / V + acc * (1.0 - 1.0 / V)
    off = (1.0 - acc) / (V - 1)
    p = torch.full((N, n, V), off, device=DEV)
    p.scatter_(2, world.unsqueeze(-1), acc)
    return p


def onehot(w, V):
    return torch.nn.functional.one_hot(w, V).float()


def make_perms(M, V, A, seed):
    """M relabelings [M,V], perms[0]=identity, respecting the S_A x S_{V-A} stabilizer when A is set
    (mirrors groupavg_rloo._score)."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(M):
        if A is not None and 0 < A < V:
            rows.append(torch.cat([torch.randperm(A, generator=g),
                                   A + torch.randperm(V - A, generator=g)]))
        else:
            rows.append(torch.randperm(V, generator=g))
    perms = torch.stack(rows)
    perms[0] = torch.arange(V)
    return perms


def measure(world, lab, reward_fn, V, A, acc, K, M, seed, chunk=64, sharpness=False):
    """Return dict with W, Var_tot, Var_btw, ratio for one (task, acc). Batched over instances."""
    torch.manual_seed(seed)
    p_all = perception_from_truth(world, V, acc, sharpness)      # [N,n,V]
    N, n, _ = p_all.shape
    perms = make_perms(M, V, A, seed)                           # [M,V] shared relabelings
    # accumulators for total / between variance we compute in two passes (need global means).
    van_terms = []    # r*s vanilla, per sample, flattened   [., n*V]
    rb_terms = []     # r*sbar_orbit, per sample              [., n*V]
    within = []       # r^2 * within-orbit weighted var, per sample  [.]
    for s in range(0, N, chunk):
        p = p_all[s:s + chunk]                                  # [b,n,V]
        b = p.shape[0]
        y = lab[s:s + chunk]                                   # [b]
        w = ga.sample_worlds(p, K)                             # [b,K,n]
        r = (reward_fn(w).long() == y[:, None]).float()        # [b,K] orbit-invariant reward
        s_van = onehot(w, V) - p.unsqueeze(1)                  # [b,K,n,V] = dlog q/dlogit
        wr = perms[:, w].permute(1, 2, 0, 3).contiguous()      # [b,K,M,n] relabeled worlds
        s_rel = onehot(wr, V) - p.view(b, 1, 1, n, V)          # [b,K,M,n,V]
        logq = ga.world_logq_multi(p, wr)                      # [b,K,M]
        # Section 6, variance diagnostic. Use the weights from Algorithm 1, line 11 for each world.
        wts = torch.softmax(logq, dim=-1)                      # [b,K,M] q-weighted orbit posterior
        sbar = (wts.view(b, K, M, 1, 1) * s_rel).sum(2)        # [b,K,n,V] q-weighted orbit mean
        dev = s_rel - sbar.unsqueeze(2)                        # [b,K,M,n,V]
        wvar = (wts * (dev * dev).sum((-1, -2))).sum(-1)       # [b,K] within-orbit weighted var (trace)
        within.append((r * r * wvar).reshape(-1))             # r^2-weighted
        van_terms.append((r.unsqueeze(-1).unsqueeze(-1) * s_van).reshape(b * K, n * V))
        rb_terms.append((r.unsqueeze(-1).unsqueeze(-1) * sbar).reshape(b * K, n * V))
    van = torch.cat(van_terms); rb = torch.cat(rb_terms); wth = torch.cat(within)
    var_tot = ((van - van.mean(0)) ** 2).sum(1).mean().item()  # trace of cov of r*s
    var_btw = ((rb - rb.mean(0)) ** 2).sum(1).mean().item()    # trace of cov of r*sbar
    W = wth.mean().item()
    ratio = W / var_tot if var_tot > 0 else float("nan")
    pos = (van.abs().sum(1) > 0).float().mean().item()         # fraction of samples with r=1
    return dict(acc=acc, W=round(W, 6), var_tot=round(var_tot, 6), var_btw=round(var_btw, 6),
                ratio=round(ratio, 4), check=round(W + var_btw, 6), pos_frac=round(pos, 3),
                N=N, K=K, M=M)


# task suite: (name, kind, V, m_edges, A) ; kind selects generator + reward
SUITE = [
    ("hasrep",   "set",   10, None, None),
    ("connV6",   "graph",  6, 7,    None),
    ("connV8",   "graph",  8, 10,   None),
    ("connV10",  "graph", 10, 14,   None),
    ("reachL3",  "graph",  6, 7,    None),
    ("reachL4",  "graph",  6, 7,    None),
    ("col3",     "graph",  6, 7,    None),
    ("bip",      "graph",  6, 7,    None),
    ("ham",      "graph",  8, 10,   None),
    ("connsubA5",  "graph", 10, 14, 5),
    ("connsubA7",  "graph", 10, 14, 7),
    ("connsubA9",  "graph", 10, 14, 9),
]


def build_task(name, kind, V, m_edges, A, N, seed):
    """Return (world[N,n], lab[N], reward_fn) using the real balanced generators."""
    ypool = make_ypool(V)
    if kind == "set":
        n = 4                                                  # has-a-repeat: n=4 digits over V=10 (paper)
        idx, lab = ga.gen_sets(ypool, n, N, seed, True, V)
        reward_fn = ga.has_rep
        world = ypool[idx]
        return world, lab, reward_fn
    # graph tasks: set graph_train globals so the reward fns and generators use the right V/m
    gt.V, gt.M_EDGES = V, m_edges
    if name.startswith("conn") and not name.startswith("connsub"):
        gen, reward_fn = gt.gen_conn_sets, gt.connected
    elif name.startswith("reach"):
        L = int(name[-1]); reward_fn = gt.reachable_within_factory(L); gen = gt.gen_reach_factory(L)
    elif name == "col3":
        gen, reward_fn = gt.gen_color_sets, gt.is_3colorable
    elif name == "bip":
        gen, reward_fn = gt.gen_2col_sets, gt.is_2colorable
    elif name == "ham":
        gen, reward_fn = gt.gen_ham_sets, gt.has_hamiltonian_cycle
    elif name.startswith("connsub"):
        reward_fn = gt.connsub_factory(A); gen = gt.gen_connsub_factory(A)
    else:
        raise ValueError(name)
    idx, lab = gen(ypool, N, seed)
    world = ypool[idx]
    return world, lab, reward_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_varratio")
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--acc", default="0.3,0.5,0.7,0.9")
    ap.add_argument("--sharpness", action="store_true",
                    help="read --acc as V-normalized sharpness t in [0,1] (0=uniform, 1=delta)")
    ap.add_argument("--tasks", default="all")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    accs = [float(a) for a in args.acc.split(",")]
    suite = SUITE if args.tasks == "all" else [t for t in SUITE if t[0] in args.tasks.split(",")]
    logf = open(os.path.join(args.out, "varratio.log"), "w")

    def log(m):
        print(m); logf.write(m + "\n"); logf.flush()

    log(f"P1.2 within-orbit variance ratio | N={args.N} K={args.K} M={args.M} seed={args.seed} accs={accs}")
    results = {}
    raw = {}
    for (name, kind, V, m_edges, A) in suite:
        world, lab, reward_fn = build_task(name, kind, V, m_edges, A, args.N, args.seed)
        ga.ORBIT_STAB_A = A                                    # respect connsub stabilizer
        rows = []
        for acc in accs:
            d = measure(world, lab, reward_fn, V, A, acc, args.K, args.M, args.seed,
                        sharpness=args.sharpness)
            rows.append(d)
            log(f"  {name:12s} V={V:2d} A={str(A):4s} acc={acc:.2f} | "
                f"ratio={d['ratio']:.3f} W={d['W']:.4g} var_tot={d['var_tot']:.4g} "
                f"var_btw={d['var_btw']:.4g} (W+btw={d['check']:.4g}) pos={d['pos_frac']:.2f}")
        results[name] = dict(V=V, A=A, rows=rows)
        raw[f"{name}_ratio"] = np.array([r["ratio"] for r in rows])
        raw[f"{name}_W"] = np.array([r["W"] for r in rows])
        ga.ORBIT_STAB_A = None
    json.dump(results, open(os.path.join(args.out, "varratio.json"), "w"), indent=1)
    np.savez(os.path.join(args.out, "varratio.npz"), accs=np.array(accs), **raw)
    log(f"WROTE {args.out}/varratio.json + varratio.npz")
    logf.close()


if __name__ == "__main__":
    main()
