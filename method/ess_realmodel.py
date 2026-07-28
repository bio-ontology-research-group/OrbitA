"""Step 2: ESS of the deployed orbit-averaging estimator on the REAL trained perceptor.

For a belief p (concept_probs [N,n,V]) we sample worlds w~p (as deployed), draw M relabelings
(identity first, as in _score), form the self-normalized weights, and report their effective sample
size ESS = 1/sum(w^2), in [1,M]. ESS~M => genuine averaging over the M draws; ESS~1 => the weights
concentrate on one relabeling. We reuse orbit_biasM.snis_avg, which returns ess.

  --converged <dir>: load every *_preds.npz (best-val concept_probs) in <dir> and report mean ESS.
  --init V m: build a freshly-initialized perception model, forward on a connectivity batch, report ESS.

This answers: does the trained model operate in the low-ESS regime (weights concentrated on one
relabeling, where the estimate equals the exact orbit average), and is ESS already low at init or high
(averaging while the belief is diffuse)?
"""
import os, glob, argparse
import numpy as np
import torch
import orbit_biasM as bm          # snis_avg(p,w,M,V,gen) -> (OM, ess); ga/gt imported inside
import graph_train as gt

DEV = bm.DEV


def ess_of_belief(p, M, R, seed=0):
    """p [N,n,V] -> mean ESS over worlds sampled from p and R relabeling draws (deployed M)."""
    N, n, V = p.shape
    gen = torch.Generator(device=DEV).manual_seed(seed)
    ess_acc = torch.zeros(N, device=DEV)
    for _ in range(R):
        w = torch.multinomial(p.reshape(-1, V), 1, generator=gen).reshape(N, n)   # w ~ p
        _, ess = bm.snis_avg(p, w, M, V, gen)
        ess_acc += ess
    return (ess_acc / R).mean().item()


def belief_stats(p):
    """mean top-1 belief and mean per-position entropy (nats) -- how peaked the perceptor is."""
    top1 = p.max(-1).values.mean().item()
    ent = (-(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum(-1)).mean().item()
    return top1, ent


def converged(dirs, M, R, Ncap, log):
    for d in dirs:
        files = sorted(glob.glob(os.path.join(d, "*_preds.npz")))
        if not files:
            log(f"  [no preds] {d}"); continue
        esss, tops, ents = [], [], []
        for f in files:
            z = np.load(f)
            p = torch.tensor(np.asarray(z["concept_probs"], dtype=np.float32), device=DEV)
            if p.shape[0] > Ncap:
                p = p[:Ncap]
            esss.append(ess_of_belief(p, M, R))
            t, e = belief_stats(p); tops.append(t); ents.append(e)
        V = p.shape[-1]
        log(f"  {os.path.basename(d):32s} V={V} M={M} | ESS={np.mean(esss):5.2f}/{M} "
            f"({np.mean(esss)/M:.2f})  top1={np.mean(tops):.3f}  ent={np.mean(ents):.3f}  "
            f"(n={len(files)} seeds)")


def init_endpoint(V, n, M, R, N, log):
    from groupavg_rloo import CNN, load, probs, set_seed
    set_seed(0)
    x, y = load(True)                                # MNIST pool
    xv = x[y < V]                                    # digits 0..V-1 are the vertex ids
    imgs = xv[: N * n].reshape(N, n, 1, 28, 28).to(DEV)
    model = CNN(V).to(DEV); model.eval()             # freshly-initialized perceptor
    with torch.no_grad():
        p = probs(model, imgs)                       # [N,n,V]
    ess = ess_of_belief(p, M, R)
    t, e = belief_stats(p)
    log(f"  INIT (fresh CNN) V={V} n={n} M={M} | ESS={ess:5.2f}/{M} ({ess/M:.2f})  top1={t:.3f}  ent={e:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--converged", nargs="*", default=[], help="dirs of *_preds.npz")
    ap.add_argument("--init", nargs=3, type=int, default=None, metavar=("V", "m", "M"))
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--Ncap", type=int, default=256)
    args = ap.parse_args()
    log = print
    log(f"ESS real-model | M={args.M} R={args.R} Ncap={args.Ncap} dev={DEV}")
    if args.converged:
        log("CONVERGED (trained best-val perceptor):")
        converged(args.converged, args.M, args.R, args.Ncap, log)
    if args.init:
        V, m, M = args.init
        log("INIT:")
        init_endpoint(V, 2 * m, M, args.R, 256, log)   # connectivity reads 2m digit images


if __name__ == "__main__":
    main()
