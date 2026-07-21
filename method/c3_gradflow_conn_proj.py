"""Connectivity analogue of c3_gradflow.py: 2D gradient-cloud projection for the combined figure.
Small-V connectivity (V=5, |G|=120) where the exact gradient is tractable by enumerating all V^n worlds.
Saves gstar/vanilla/orbit 2D clouds per seed to c3_gradflow_conn.npz (same schema as c3_gradflow.npz)."""
import itertools, numpy as np, torch
import graph_train as gt
gt.V = 5; gt.M_EDGES = 4
from groupavg_rloo import CNN, load, set_seed, _flatgrad, exact_reward_grad, probs, rloo_loss, DEV
connected = gt.connected
V, n = gt.V, 2 * gt.M_EDGES
K, M, T_CLOUD, SEEDS = 8, 16, 200, 6

allw = torch.tensor(list(itertools.product(range(V), repeat=n)), dtype=torch.long).to(DEV)
with torch.no_grad():
    cmask = connected(allw).float()
idxn = torch.arange(n, device=DEV)

def exact_p1_conn(p):
    logp = p.clamp_min(1e-9).log(); B = p.shape[0]; P1 = torch.zeros(B, device=p.device)
    for s in range(0, allw.shape[0], 40000):
        wc = allw[s:s + 40000]; cm = cmask[s:s + 40000]
        P1 = P1 + (logp[:, idxn[None, :], wc].sum(-1).exp() * cm[None, :]).sum(-1)
    return P1.clamp(1e-6, 1 - 1e-6)

def draws(model, imgs, yb, Morb, T):
    D = []
    for _ in range(T):
        model.zero_grad(set_to_none=True)
        rloo_loss(probs(model, imgs), yb, K, Morb, world_label=connected).backward()
        D.append(_flatgrad(model).detach().clone())
    model.zero_grad(set_to_none=True)
    return torch.stack(D)

x, ylab = load(True)
out = {}
for seed in range(SEEDS):
    set_seed(seed)
    model = CNN(V=V).to(DEV)
    idx, lab = gt.gen_conn_sets(ylab, 128, seed)
    imgs = x[idx].to(DEV); yb = lab.to(DEV)
    gstar = exact_reward_grad(model, imgs, yb, exact_p1_conn).detach()
    Vd = draws(model, imgs, yb, 0, T_CLOUD)
    Od = draws(model, imgs, yb, M, T_CLOUD)
    e1 = gstar / gstar.norm().clamp_min(1e-12)
    R = Vd - gstar[None]; R = R - (R @ e1)[:, None] * e1[None]
    _, _, Vt = torch.linalg.svd(R, full_matrices=False)
    e2 = Vt[0]; e2 = e2 - (e2 @ e1) * e1; e2 = e2 / e2.norm().clamp_min(1e-12)
    proj = lambda A: torch.stack([A @ e1, A @ e2], dim=-1).cpu().numpy()
    out[f"gstar_seed{seed}"] = proj(gstar[None])
    out[f"vanilla_seed{seed}"] = proj(Vd)
    out[f"orbit_seed{seed}"] = proj(Od)
    cv = float((Vd @ e1 / Vd.norm(dim=1).clamp_min(1e-12)).mean())
    co = float((Od @ e1 / Od.norm(dim=1).clamp_min(1e-12)).mean())
    print(f"seed{seed}: cos(vanilla)={cv:+.3f} cos(orbit)={co:+.3f}", flush=True)
out["meta"] = np.array([V, n, K, M, T_CLOUD, SEEDS])
np.savez("c3_gradflow_conn.npz", **out)
print("SAVED_OK c3_gradflow_conn.npz")
