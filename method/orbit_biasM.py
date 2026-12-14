"""P1.4 -- measure the finite-M bias of the deployed orbit-average. The estimator we ship replaces the exact
orbit average O (the q-weighted mean of the score over the WHOLE group G) with a self-normalized mean over M
sampled relabelings (Eq. orbitavg); this SNIS estimate is biased at finite M and consistent as M->inf. We
verify that directly on small groups where the exact average is enumerable: V=5 connectivity (|G|=5!=120)
and V=6 (|G|=6!=720). For each sampled world w:
  O_exact(w) = softmax over ALL |G| relabelings of logq(g.w) , dotted with the score s(g.w)=onehot(g.w)-p
  O_M(w)     = the deployed SNIS estimate over M sampled relabelings (first = identity, as in _score)
We estimate E[O_M] by averaging O_M over R independent relabeling draws, and report the bias
  ||E[O_M] - O_exact|| (absolute) and / ||O_exact|| (relative), averaged over worlds, vs M.
Expectation: relative bias ~ 1/M, -> 0 as M grows (consistency), nonzero but small at the M we deploy.

Score in logit coords s = onehot(w)-p (= dlog q/dlogit), no backward. Controlled perception (mass on the
true label, V-normalized sharpness t). Logs -> <out>/biasM.log ; arrays -> <out>/biasM.npz ; summary json.
Run on a remote; CPU/GPU, minutes.
"""
import os, json, argparse, itertools
import numpy as np
import torch
import groupavg_rloo as ga
import graph_train as gt

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_ypool(V, per=4000):
    return torch.arange(V).repeat_interleave(per)


def perception(world, V, t):
    """acc = 1/V + t*(1-1/V) mass on the true id (t=0 uniform, t=1 delta), rest uniform. -> p [N,n,V]."""
    N, n = world.shape
    acc = 1.0 / V + t * (1.0 - 1.0 / V)
    off = (1.0 - acc) / (V - 1)
    p = torch.full((N, n, V), off, device=DEV)
    p.scatter_(2, world.unsqueeze(-1).to(DEV), acc)
    return p


def onehot(w, V):
    return torch.nn.functional.one_hot(w, V).float()


def all_perms(V):
    return torch.tensor(list(itertools.permutations(range(V))), device=DEV)   # [|G|,V]


def score_of(p, wr, V):
    """p[B,n,V], wr[B,P,n] relabeled worlds -> (s[B,P,n,V], logq[B,P])."""
    B, P, n = wr.shape
    s = onehot(wr, V) - p.unsqueeze(1)                              # [B,P,n,V]
    logq = ga.world_logq_multi(p, wr.unsqueeze(1)).squeeze(1)       # [B,P]  (K=1 slot)
    return s, logq


# Appendix H. Enumerate the group to obtain the reference score for the finite-M error.
def exact_orbit_avg(p, w, G, V):
    """O_exact[B,n,V] = softmax_g logq(g.w) . s(g.w), over ALL |G| perms G[|G|,V]."""
    wr = G[:, w].permute(1, 0, 2).contiguous()                     # [B,|G|,n]
    s, logq = score_of(p, wr, V)
    wts = torch.softmax(logq, dim=-1)                              # [B,|G|]
    return (wts.unsqueeze(-1).unsqueeze(-1) * s).sum(1)            # [B,n,V]


# Appendix H. Estimate the same score with the sampled pool of Algorithm 1.
def snis_avg(p, w, M, V, gen):
    """One deployed SNIS estimate O_M[B,n,V] over M relabelings (perms[0]=identity, as _score).
    Also returns the effective sample size of the self-normalized weights, ess[B] in [1,M]:
    ess=M => uniform weights (genuine averaging over the M draws); ess->1 => the weights
    concentrate on one relabeling."""
    B, n = w.shape
    rows = [torch.arange(V, device=DEV)]
    rows += [torch.randperm(V, device=DEV, generator=gen) for _ in range(M - 1)]
    perms = torch.stack(rows)                                      # [M,V]
    wr = perms[:, w].permute(1, 0, 2).contiguous()                # [B,M,n]
    s, logq = score_of(p, wr, V)
    wts = torch.softmax(logq, dim=-1)                             # [B,M]  self-normalized weights
    ess = 1.0 / wts.pow(2).sum(-1)                               # [B]  (Kish) ESS, in [1,M]
    OM = (wts.unsqueeze(-1).unsqueeze(-1) * s).sum(1)            # [B,n,V]
    return OM, ess


def measure_task(V, m_edges, t, Ms, N, R, seed, log):
    gt.V, gt.M_EDGES = V, m_edges
    ypool = make_ypool(V)
    idx, lab = gt.gen_conn_sets(ypool, N, seed)
    world = ypool[idx].to(DEV)                                    # [N,n]
    p = perception(world, V, t)                                   # [N,n,V]
    G = all_perms(V)
    Oex = exact_orbit_avg(p, world, G, V)                        # [N,n,V]
    ex_norm = Oex.flatten(1).norm(dim=1).mean().item()           # mean ||O_exact||
    gen = torch.Generator(device=DEV).manual_seed(seed)
    out = []
    for M in Ms:
        acc = torch.zeros_like(Oex)                              # sum of O_M over R draws
        ess_acc = torch.zeros(Oex.shape[0], device=DEV)          # sum of per-world ESS over R draws
        for _ in range(R):
            OM, ess = snis_avg(p, world, M, V, gen)
            acc += OM
            ess_acc += ess
        EOM = acc / R                                            # E[O_M] estimate
        bias = (EOM - Oex).flatten(1).norm(dim=1)               # ||E[O_M]-O_exact|| per world
        ab = bias.mean().item(); rel = ab / ex_norm
        ess_mean = (ess_acc / R).mean().item()                  # mean ESS over worlds and R draws
        out.append(dict(M=M, abs_bias=round(ab, 5), rel_bias=round(rel, 5),
                        ess=round(ess_mean, 2), ess_frac=round(ess_mean / M, 3)))
        log(f"    V={V} |G|={G.shape[0]:4d} t={t:.2f} M={M:4d} | rel_bias={rel:.4f} abs={ab:.4g} "
            f"| ESS={ess_mean:5.1f}/{M} ({ess_mean / M:.2f})  (||O_exact||={ex_norm:.4g})")
    return dict(V=V, G=int(G.shape[0]), t=t, ex_norm=ex_norm, rows=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_biasM")
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--R", type=int, default=1000)
    ap.add_argument("--t", type=float, default=None,
                    help="single perception sharpness; default sweeps a range (0=uniform,1=delta)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "biasM.log"), "w")

    def log(m):
        print(m); logf.write(m + "\n"); logf.flush()

    # Sweep perception sharpness so ESS is seen as a function of how peaked the belief is:
    # low t (near-uniform, early training) -> is it still averaging? high t (peaked, late) -> concentrated?
    t_list = [args.t] if args.t is not None else [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    log(f"P1.4 finite-M SNIS bias + ESS | N={args.N} R={args.R} t={t_list} seed={args.seed} dev={DEV}")
    tasks = [(5, 6, [1, 2, 4, 8, 16, 32, 64, 120]),
             (6, 7, [1, 2, 4, 8, 16, 32, 64, 128])]
    results = {}
    raw = {}
    for t in t_list:
        for V, m, Ms in tasks:
            log(f"  connectivity V={V} m={m}  (t={t})")
            r = measure_task(V, m, t, Ms, args.N, args.R, args.seed, log)
            key = f"connV{V}_t{t}"
            results[key] = r
            raw[f"{key}_M"] = np.array([row["M"] for row in r["rows"]])
            raw[f"{key}_rel"] = np.array([row["rel_bias"] for row in r["rows"]])
            raw[f"{key}_ess"] = np.array([row["ess"] for row in r["rows"]])
    json.dump(results, open(os.path.join(args.out, "biasM.json"), "w"), indent=1)
    np.savez(os.path.join(args.out, "biasM.npz"), **raw)
    log(f"WROTE {args.out}/biasM.json + biasM.npz")
    logf.close()


if __name__ == "__main__":
    main()
