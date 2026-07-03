"""
Multi-card reasoning shortcuts (Phase B): N playing cards, supervised ONLY on the sum
of their values. The sum's weighted model count is a CONVOLUTION of the per-card value
distributions -- a real, differentiable arithmetic circuit (no ASP solver needed):

    P(result=R | imgs) = (pi_1 * pi_2 * ... * pi_N)(R)        ( * = convolution )

The convolution acts on the VALUE (orbit) distributions pi; the within-value (which
card) part q is exactly what the circuit marginalises away -- and what our within-orbit
factorization calibrates. So the within-orbit RS now sits inside a genuine circuit.

prodsum = within-value reasoning shortcuts; sum = identifiable control. We train on
multi-card hands and evaluate the per-card perception on the single-card eval set.

Run:  uv run rs_cards_multi.py --value_map prodsum --n_cards 2 --seeds 3 --epochs 25
"""

import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F

import rs_cards as rc

DEV = rc.DEV


def build_value_grid():
    """Scatter matrix S:[L,V] (label-value dist -> dense integer grid) + grid offset."""
    labels = rc.LABELS
    min_v, max_v = min(labels), max(labels)
    V = max_v - min_v + 1
    S = torch.zeros(len(labels), V)
    for j, v in enumerate(labels):
        S[j, v - min_v] = 1.0
    return S, min_v, V


def make_hands(y, n_cards, n_hands, seed):
    """Sample n_hands of n_cards (with replacement) from a single-card pool y.
    Returns card-index tuples [n_hands, n_cards] and their value sums [n_hands]."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(y), (n_hands, n_cards), generator=g)
    vals = torch.tensor([rc.VAL[int(c)] for c in y])
    return idx, vals[idx].sum(1)


def conv_result(dense, L):
    """dense:[B,n,V] per-card value dists on the integer grid -> result dist [B,L]."""
    Ff = torch.fft.rfft(dense, n=L, dim=2)
    return torch.fft.irfft(Ff.prod(1), n=L, dim=1).clamp_min(1e-9)


def _value_dist(model, xb, factorized):
    """Per-card value distribution pi (over rc.LABELS) for a normalized image batch."""
    if factorized:
        a, w = model(xb)
        return F.softmax(a, dim=1), w
    p = F.softmax(model(xb), dim=1)
    return rc.label_logp(p).exp(), None


def train_multi(x, idx, result, n_cards, epochs, seed, factorized,
                orbit_lambda=0.0, uniform_within=False, lr=1e-3, bs=128):
    rc.set_seed(seed)
    model = (rc.FactorizedCardCNN() if factorized else rc.CardCNN()).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    S, min_v, V = build_value_grid(); S = S.to(DEV)
    L = n_cards * (V - 1) + 1
    res_idx = (result - n_cards * min_v).long()
    nH = idx.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(nH)
        for i in range(0, nH, bs):
            b = perm[i:i + bs]
            xb = rc.norm(x[idx[b].reshape(-1)].to(DEV))          # [B*n,3,H,W]
            pi, w = _value_dist(model, xb, factorized)           # [B*n,L]
            dense = (pi @ S).view(len(b), n_cards, V)            # [B,n,V]
            out = conv_result(dense, L)                          # [B,L]
            loss = F.nll_loss(torch.log(out), res_idx[b].to(DEV))
            if factorized and not uniform_within and orbit_lambda > 0:
                wv = w.view(len(b), n_cards, -1)
                loss = loss + orbit_lambda * sum(
                    rc.within_orbit_kl(wv[:, k, :]) for k in range(n_cards)) / n_cards
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def value_dists_all(model, x, factorized, bs=1024):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            pi, _ = _value_dist(model, rc.norm(x[i:i + bs].to(DEV)), factorized)
            out.append(pi.cpu())
    return torch.cat(out)


def result_acc(pi_all, idx_e, result_e, n_cards):
    S, min_v, V = build_value_grid()
    L = n_cards * (V - 1) + 1
    dense = pi_all @ S
    correct = 0
    for i in range(0, idx_e.shape[0], 4096):
        d = dense[idx_e[i:i + 4096]]
        pred = conv_result(d, L).argmax(1) + n_cards * min_v
        correct += (pred == result_e[i:i + 4096]).sum().item()
    return correct / idx_e.shape[0]


# ---------------- NeSyDM baseline (standalone; exact-convolution L_y) ----------------
# Masked discrete diffusion over the concept vector (van Krieken et al. 2025), specialised
# to 2 cards with an EXACT convolutional L_y (no RLOO). Each card's denoiser is conditioned
# on the OTHER card's current (un)masked token -- that conditioning is where the joint
# dependencies come from. Standalone: it is NOT told the orbits.

MASK = rc.NC  # mask token index (= 52)


class NeSyDMDenoiser(torch.nn.Module):
    def __init__(self, E=64, H=256, feat=256):
        super().__init__()
        self.cnn = rc.CardCNN()
        self.tok = torch.nn.Embedding(rc.NC + 1, E)        # 52 cards + MASK
        self.tmlp = torch.nn.Sequential(torch.nn.Linear(1, E), torch.nn.SiLU(),
                                        torch.nn.Linear(E, E))
        self.comb = torch.nn.Sequential(torch.nn.Linear(feat + 3 * E, H), torch.nn.SiLU(),
                                        torch.nn.Linear(H, H), torch.nn.SiLU())
        self.head = torch.nn.Linear(H, rc.NC)

    def forward(self, imgs, ct, t):
        B, n = ct.shape
        h = self.cnn.feats(rc.norm(imgs.reshape(B * n, *imgs.shape[2:]))).view(B, n, -1)
        e_self = self.tok(ct)                              # [B,n,E] own token
        e_ctx = e_self.sum(1, keepdim=True).expand(-1, n, -1)  # all-slots context (sees other card)
        et = self.tmlp(t[:, None]).unsqueeze(1).expand(B, n, -1)
        z = self.comb(torch.cat([h, e_self, e_ctx, et], -1))
        return self.head(z)                                # [B,n,52]


def denoiser_pi(model, imgs, ct, t):
    """p_theta(c0|ct,x) per slot, with carry-over for already-unmasked slots."""
    pi = F.softmax(model(imgs, ct, t), dim=-1)
    known = ct < rc.NC
    if known.any():
        oh = F.one_hot(ct.clamp(max=rc.NC - 1), rc.NC).float()
        pi = torch.where(known.unsqueeze(-1), oh, pi)
    return pi


@torch.no_grad()
def variational_sample(model, imgs, y, pairval):
    """Exact q(c0|y,x): sample a card pair consistent with sum=y from the fully-masked
    denoiser marginals (enumerate the 52x52 pairs, restrict to the constraint)."""
    B, n = imgs.shape[0], imgs.shape[1]
    ct = imgs.new_full((B, n), MASK, dtype=torch.long)
    pi = denoiser_pi(model, imgs, ct, torch.ones(B, device=imgs.device))
    J = pi[:, 0].unsqueeze(2) * pi[:, 1].unsqueeze(1)      # [B,52,52]
    keep = (pairval.unsqueeze(0) == y.view(B, 1, 1)).float()
    Jc = (J * keep + 1e-9 * keep).reshape(B, -1)
    Jc = Jc / Jc.sum(1, keepdim=True).clamp_min(1e-12)
    idx = torch.multinomial(Jc, 1).squeeze(1)
    return torch.stack([idx // rc.NC, idx % rc.NC], 1)     # [B,2]


def train_nesydm(x, idx_tr, res_tr, n_cards, epochs, seed,
                 lr=3e-4, bs=64, gamma_c=2e-5, gamma_h=0.01,
                 orbit_reg=False, orbit_lambda=1.0):
    assert n_cards == 2, "NeSyDM baseline implemented for 2 cards"
    rc.set_seed(seed)
    model = NeSyDMDenoiser().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    S, min_v, V = build_value_grid(); S = S.to(DEV); L = n_cards * (V - 1) + 1
    res_idx = (res_tr - n_cards * min_v).long()
    pairval = torch.tensor([[rc.VAL[a] + rc.VAL[b] for b in range(rc.NC)]
                            for a in range(rc.NC)], device=DEV)
    nH = idx_tr.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(nH)
        for i in range(0, nH, bs):
            b = perm[i:i + bs]
            imgs = x[idx_tr[b]].to(DEV)                    # [B,2,3,H,W]
            y = res_tr[b].to(DEV); yi = res_idx[b].to(DEV)
            t = torch.rand(len(b), device=DEV).clamp_min(0.02)
            c0 = variational_sample(model, imgs, y, pairval)            # [B,2] (no grad)
            ctmask = torch.rand(c0.shape, device=DEV) > (1 - t)[:, None]
            ct = torch.where(ctmask, torch.full_like(c0, MASK), c0)
            pi = denoiser_pi(model, imgs, ct, t)                        # [B,2,52]
            logpc = torch.log(pi.gather(2, c0.unsqueeze(2)).squeeze(2).clamp_min(1e-8)).mean(1)
            valdist = rc.label_logp(pi.reshape(-1, rc.NC)).exp()        # cards -> values [B*n, |LABELS|]
            dense = (valdist @ S).view(len(b), n_cards, V)
            out = conv_result(dense, L)
            logpy = torch.log(out.gather(1, yi.unsqueeze(1)).squeeze(1).clamp_min(1e-8))
            tw = 1.0 / t
            loss = (-logpy * tw).mean() + gamma_c * (-logpc * tw).mean()
            pim = denoiser_pi(model, imgs, torch.full_like(ct, MASK), torch.ones(len(b), device=DEV))
            if orbit_reg:
                # HoTT plug-in: orbit-TARGETED within-orbit consistency replaces the generic
                # entropy. Pull the denoiser marginal toward its own orbit-average (uniform
                # within each value-class) -- surgical, so no across-value flattening / knife-edge.
                pf = pim.reshape(-1, rc.NC)
                pbar = rc.symmetrize(pf).detach()
                reg = (pf * (torch.log(pf.clamp_min(1e-8)) - torch.log(pbar.clamp_min(1e-8)))).sum(-1).mean()
                loss = loss + orbit_lambda * reg
            else:
                # standalone NeSyDM: CONDITIONAL entropy over the card pairs consistent with
                # sum=y (exact over 52x52). Spreads within-orbit but conflates across-value
                # uncertainty -> the knife-edge in gamma_H.
                J = pim[:, 0].unsqueeze(2) * pim[:, 1].unsqueeze(1)
                keep = (pairval.unsqueeze(0) == y.view(len(b), 1, 1)).float()
                Jc = J * keep
                Jc = Jc / Jc.sum((1, 2), keepdim=True).clamp_min(1e-12)
                Hq = -(Jc * torch.log(Jc.clamp_min(1e-12))).sum((1, 2)).mean()
                loss = loss - gamma_h * Hq
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def nesydm_posterior(model, x, bs=512):
    """Per-card marginal posterior [N,52] (denoiser marginal: a single card paired with a
    masked slot, fully masked, t=1 -- matches the training context)."""
    out = []
    for i in range(0, len(x), bs):
        imgs = x[i:i + bs].to(DEV)
        imgs2 = torch.stack([imgs, imgs], 1)               # slot-1 image is irrelevant to slot-0
        ct = imgs2.new_full((imgs2.shape[0], 2), MASK, dtype=torch.long)
        pi = denoiser_pi(model, imgs2, ct, torch.ones(imgs2.shape[0], device=imgs2.device))
        out.append(pi[:, 0].cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--value_map", choices=["prodsum", "sum"], default="prodsum")
    ap.add_argument("--n_cards", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--res", type=int, default=96)
    ap.add_argument("--orbit_lambda", type=float, default=1.0)
    ap.add_argument("--train_hands", type=int, default=20000)
    ap.add_argument("--eval_hands", type=int, default=4000)
    ap.add_argument("--nesydm", type=int, default=1, help="include the NeSyDM baseline (n_cards=2)")
    ap.add_argument("--nesydm_gh_grid", default="0.01",
                    help="comma list of NeSyDM entropy weights gamma_H to sweep")
    ap.add_argument("--nesydm_orbit", type=int, default=0,
                    help="also run the HoTT hybrid: NeSyDM with within-orbit consistency")
    ap.add_argument("--nesydm_orbit_grid", default="1.0",
                    help="comma list of within-orbit lambdas for the hybrid")
    ap.add_argument("--out", default="results_cards_multi.json")
    args = ap.parse_args()

    rc.RES = args.res
    rc.setup_value_map(args.value_map)
    confusable = [c for c in range(rc.NC) if rc.OSZ[c] > 1]
    identifiable = [c for c in range(rc.NC) if rc.OSZ[c] == 1]
    print(f"device={DEV}  value_map={rc.VALMAP}  n_cards={args.n_cards}  "
          f"#values={len(rc.LABELS)}  orbit_sizes={sorted(set(rc.OSZ.values()))}  "
          f"#id={len(identifiable)}  #conf={len(confusable)}")

    xtr, ytr = rc.load_split("train")
    xv, yv = rc.load_split("valid"); xt, yt = rc.load_split("test")
    xte, yte = torch.cat([xv, xt]), torch.cat([yv, yt])
    idx_tr, res_tr = make_hands(ytr, args.n_cards, args.train_hands, seed=0)
    idx_ev, res_ev = make_hands(yte, args.n_cards, args.eval_hands, seed=1)
    print(f"train_hands={len(res_tr)}  eval_hands={len(res_ev)}  eval_cards={len(yte)}")

    def concept_row(posts, res_accs):
        cf = [rc.concept_metrics(p, yte, subset=confusable) for p in posts]
        idm = [rc.concept_metrics(p, yte, subset=identifiable) for p in posts]
        m = lambda rows, k: float(np.mean([r[k] for r in rows]))
        return dict(result_acc=float(np.mean(res_accs)),
                    id_acc=m(idm, "acc"), id_ece=m(idm, "ece"),
                    conf_acc=m(cf, "acc"), conf_ece=m(cf, "ece"),
                    conf_conf=m(cf, "conf"), conf_ent=m(cf, "entropy"))

    base_post, base_racc, arch_post, arch_racc, reg_post, reg_racc = [], [], [], [], [], []
    for s in range(args.seeds):
        mb = train_multi(xtr, idx_tr, res_tr, args.n_cards, args.epochs, s, factorized=False)
        base_post.append(rc.posterior(mb, xte))
        base_racc.append(result_acc(value_dists_all(mb, xte, False), idx_ev, res_ev, args.n_cards))
        ma = train_multi(xtr, idx_tr, res_tr, args.n_cards, args.epochs, s, factorized=True,
                         uniform_within=True)
        arch_post.append(rc.posterior_factorized(ma, xte, uniform_within=True))
        arch_racc.append(result_acc(value_dists_all(ma, xte, True), idx_ev, res_ev, args.n_cards))
        mr = train_multi(xtr, idx_tr, res_tr, args.n_cards, args.epochs, s, factorized=True,
                         orbit_lambda=args.orbit_lambda, uniform_within=False)
        reg_post.append(rc.posterior_factorized(mr, xte, uniform_within=False))
        reg_racc.append(result_acc(value_dists_all(mr, xte, True), idx_ev, res_ev, args.n_cards))

    ours_post = [rc.symmetrize(p) for p in base_post]   # inference-time orbit-average
    rows = {
        "base": concept_row(base_post, base_racc),
        "ours-orbit (inference)": concept_row(ours_post, base_racc),
        "ours-fact arch": concept_row(arch_post, arch_racc),
        f"ours-fact reg (l={args.orbit_lambda:g})": concept_row(reg_post, reg_racc),
    }

    if args.nesydm and args.n_cards == 2:
        for gh in [float(v) for v in args.nesydm_gh_grid.split(",")]:
            nesy_post, nesy_racc = [], []
            for s in range(args.seeds):
                mn = train_nesydm(xtr, idx_tr, res_tr, args.n_cards, args.epochs, s, gamma_h=gh)
                post = nesydm_posterior(mn, xte)
                nesy_post.append(post)
                nesy_racc.append(result_acc(rc.label_logp(post).exp(), idx_ev, res_ev, args.n_cards))
            rows[f"NeSyDM gH={gh:g}"] = concept_row(nesy_post, nesy_racc)
        if args.nesydm_orbit:
            for ol in [float(v) for v in args.nesydm_orbit_grid.split(",")]:
                hp, hr = [], []
                for s in range(args.seeds):
                    mn = train_nesydm(xtr, idx_tr, res_tr, args.n_cards, args.epochs, s,
                                      orbit_reg=True, orbit_lambda=ol)
                    post = nesydm_posterior(mn, xte)
                    hp.append(post)
                    hr.append(result_acc(rc.label_logp(post).exp(), idx_ev, res_ev, args.n_cards))
                rows[f"NeSyDM+orbit l={ol:g}"] = concept_row(hp, hr)

    print("\n===================== SUMMARY =====================")
    print(f"value_map={rc.VALMAP}  n_cards={args.n_cards}  seeds={args.seeds}  epochs={args.epochs}")
    print("  method                        result | id: acc  ece | conf: acc  conf  ece  entropy")
    for name, r in rows.items():
        print(f"  {name:<28}{r['result_acc']:.3f} |  {r['id_acc']:.3f} {r['id_ece']:.3f}  |  "
              f"{r['conf_acc']:.3f} {r['conf_conf']:.3f} {r['conf_ece']:.3f} {r['conf_ent']:.3f}")
    print("\nReading: per-card concepts are now supervised only THROUGH the sum (a real")
    print("convolutional circuit). prodsum still leaves within-value orbits unidentifiable;")
    print("ours calibrates them (conf->1/orbit, ece down) on the raw posterior while the")
    print("circuit keeps result accuracy. sum is the identifiable control.")

    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
