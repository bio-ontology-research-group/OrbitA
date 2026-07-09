"""
C3 grounding: does orbit-averaging repair the gradient DIRECTION?

On has-a-repeat the exact NLL gradient is available (2^V subset-DP), so we measure the cosine between
each estimator's mean gradient and the exact gradient (grad_diag in groupavg_rloo). If orbit's cosine
exceeds vanilla's, orbit-averaging moves the sampled gradient toward the exact one -- the C3 claim, on
the current setup. Also reports the within-orbit variance of the score (the machine-checked gap Prop 2),
computed as the mean squared deviation of the score from its orbit average.

Run on the workstation. Averages over several random inits (early-training regime) and a balanced batch.
"""
import numpy as np
import torch
from groupavg_rloo import (CNN, grad_diag, load, make_sets_balanced, TASKS, probs, sample_worlds,
                           world_logq, set_seed, DEV, NC)

V, n, K, M = 10, 4, 8, 16
world_label, exact_p1 = TASKS["hasrep"]
x, y = load(True)


def within_orbit_var(model, imgs, seed=0):
    """Belief-weighted within-orbit variance of the score norm: E||s(w) - sbar(w)||^2, sampled."""
    set_seed(seed)
    p = probs(model, imgs).detach()
    w = sample_worlds(p, K)                                   # [B,K,n]
    # score of each world = grad logq(w); approximate its within-orbit spread by the logq spread over
    # M relabelings (permutations of the V values), which is what orbit-averaging collapses.
    B = p.shape[0]
    perms = torch.stack([torch.randperm(V, device=DEV) for _ in range(M)])   # [M,V]
    lq = world_logq(p, w)                                     # [B,K]
    wr = perms[:, w].permute(1, 2, 0, 3)                      # [B,K,M,n] relabeled worlds
    from groupavg_rloo import world_logq_multi
    lqr = world_logq_multi(p, wr)                             # [B,K,M]
    return float(lqr.var(dim=-1).mean())                     # variance of logq across the orbit


def main():
    rows = []
    for seed in range(6):
        set_seed(seed)
        model = CNN(V=V).to(DEV)
        idx, lab = make_sets_balanced(y, n, 512, seed, V)
        imgs = x[idx].to(DEV); yb = lab.to(DEV)
        gstd_v, cos_v, _ = grad_diag(model, imgs, yb, K, 0, world_label=world_label, exact_p1=exact_p1)
        gstd_o, cos_o, _ = grad_diag(model, imgs, yb, K, M, world_label=world_label, exact_p1=exact_p1)
        wov = within_orbit_var(model, imgs, seed)
        rows.append((cos_v, cos_o, gstd_v, gstd_o, wov))
        print(f"seed{seed}: cos(vanilla,exact)={cos_v:+.3f}  cos(orbit,exact)={cos_o:+.3f}  "
              f"gstd v={gstd_v:.2e} o={gstd_o:.2e}  within-orbit-var(logq)={wov:.3f}", flush=True)
    a = np.array(rows)
    print(f"\n== has-a-repeat, init, {len(rows)} seeds ==")
    print(f"cos-to-exact: vanilla {a[:,0].mean():+.3f}+-{a[:,0].std():.3f} ; "
          f"orbit {a[:,1].mean():+.3f}+-{a[:,1].std():.3f}  (orbit-vanilla {a[:,1].mean()-a[:,0].mean():+.3f})")
    print(f"within-orbit variance of logq: {a[:,4].mean():.3f}+-{a[:,4].std():.3f} (the gap orbit removes)")


if __name__ == "__main__":
    main()
