"""
Gradient-flow data for the paper figure (real gradients, not schematic). On has-a-repeat at
initialization, save the actual parameter-space gradient vectors and their 2D projection:

  g*      : the EXACT NLL gradient (2^V subset-DP, exact_reward_grad in groupavg_rloo).
  V(w)    : several vanilla RLOO gradient draws (M=0).
  O(w)    : several OrbitA gradient draws (M=16, S_V value-relabel orbit-averaged score).

Projection plane: axis 1 = g* direction (e1 = g*/||g*||); axis 2 = leading PC of the (V draws - g*)
residuals, orthogonalized against e1 (= the dominant vanilla-noise direction). g* lands on axis 1;
the vanilla cloud spreads along axis 2 (high variance, poorly aligned), the orbit cloud is tighter.

Saves c3_gradflow.npz with, per seed s: gstar_seed{s} [1,2], vanilla_seed{s} [T,2], orbit_seed{s} [T,2],
plus e1/e2 diagnostics. Also prints grad_diag cosines (T=12, matching c3_diag) to confirm ~0.09 / ~0.48.

Run on the workstation: uv run --project .. python c3_gradflow.py
"""
import numpy as np
import torch
from groupavg_rloo import (CNN, load, make_sets_balanced, TASKS, probs, rloo_loss,
                           exact_reward_grad, _flatgrad, grad_diag, set_seed, DEV)

V, n, K, M = 10, 4, 8, 16
T_CLOUD = 200                                            # draws per estimator for the cloud
SEEDS = 6                                                # match c3_diag (6-seed cosine average)
world_label, exact_p1 = TASKS["hasrep"]
x, y = load(True)


def draws(model, imgs, yb, Morb, T):
    D = []
    for _ in range(T):
        model.zero_grad(set_to_none=True)
        p = probs(model, imgs)
        rloo_loss(p, yb, K, Morb, world_label).backward()
        D.append(_flatgrad(model).detach().clone())
    model.zero_grad(set_to_none=True)
    return torch.stack(D)                               # [T,P]


def main():
    out = {}
    cos_v_all, cos_o_all = [], []
    for seed in range(SEEDS):
        set_seed(seed)
        model = CNN(V=V).to(DEV)
        idx, lab = make_sets_balanced(y, n, 512, seed, V)
        imgs = x[idx].to(DEV); yb = lab.to(DEV)

        # confirming cosines FIRST (fresh RNG, exactly matching c3_diag's call order -> ~0.09/0.48)
        _, cos_v, _ = grad_diag(model, imgs, yb, K, 0, world_label=world_label, exact_p1=exact_p1)
        _, cos_o, _ = grad_diag(model, imgs, yb, K, M, world_label=world_label, exact_p1=exact_p1)
        cos_v_all.append(cos_v); cos_o_all.append(cos_o)

        gstar = exact_reward_grad(model, imgs, yb, exact_p1).detach()   # [P]
        Vd = draws(model, imgs, yb, 0, T_CLOUD)                          # [T,P] vanilla
        Od = draws(model, imgs, yb, M, T_CLOUD)                          # [T,P] orbit

        # 2D basis: e1 = exact-gradient direction; e2 = leading PC of vanilla residuals (perp e1)
        e1 = gstar / gstar.norm().clamp_min(1e-12)
        R = Vd - gstar[None]
        R = R - (R @ e1)[:, None] * e1[None]            # remove e1 component
        _, _, Vt = torch.linalg.svd(R, full_matrices=False)
        e2 = Vt[0]
        e2 = e2 - (e2 @ e1) * e1
        e2 = e2 / e2.norm().clamp_min(1e-12)

        def proj(A):                                    # [.,P] -> [.,2]
            return torch.stack([A @ e1, A @ e2], dim=-1).cpu().numpy()

        out[f"gstar_seed{seed}"] = proj(gstar[None])    # [1,2] (sits on axis 1)
        out[f"vanilla_seed{seed}"] = proj(Vd)           # [T,2]
        out[f"orbit_seed{seed}"] = proj(Od)             # [T,2]

        print(f"seed{seed}: cos(vanilla,exact)={cos_v:+.3f} cos(orbit,exact)={cos_o:+.3f} "
              f"| ||g*||={float(gstar.norm()):.3e} "
              f"vanilla-cloud axis2-std={out[f'vanilla_seed{seed}'][:,1].std():.3e} "
              f"orbit-cloud axis2-std={out[f'orbit_seed{seed}'][:,1].std():.3e}", flush=True)

    out["meta"] = np.array([V, n, K, M, T_CLOUD, SEEDS])
    out["cos_vanilla_mean"] = np.array(cos_v_all)
    out["cos_orbit_mean"] = np.array(cos_o_all)
    np.savez("c3_gradflow.npz", **out)
    print(f"\nsaved c3_gradflow.npz | mean cos-to-exact: vanilla {np.mean(cos_v_all):+.3f} "
          f"orbit {np.mean(cos_o_all):+.3f}")


if __name__ == "__main__":
    main()
