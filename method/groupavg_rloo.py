"""
Preliminary test: does ORBIT-AWARE (group-averaged) RLOO fix NeSyDM's failure on has-a-repeat?

Background: on has-a-repeat (n MNIST images, y=1 iff two digits match), NeSyDM-style SAMPLING
(RLOO) fails (~0.50) because the reward is diffuse under the S_10 value-relabeling symmetry;
exact WMC learns it (~0.96). Hypothesis: Rao-Blackwellizing the RLOO score over that S_10
symmetry (which leaves has-repeat invariant) cuts gradient variance and lets sampling learn.

Three estimators, SAME CNN + task:
  exact       : gradient of exact P(has-repeat) via subset-DP (reference; grad-std 0; ~0.96).
  rloo        : vanilla RLOO, K samples, leave-one-out baseline (NeSyDM core; expect ~0.50).
  rloo_orbit  : group-averaged RLOO -- replace each sample's score dlog q(w) with the
                q-weighted average of dlog q over M sampled S_10 relabelings of w. Relabelings
                preserve has-repeat and span w's partition-class, so this is a (self-normalized)
                Rao-Blackwell of the score over the orbit. Reward is unchanged (S_10-invariant).

Hygiene: per-epoch training log (loss + gradient-std) and per-instance predictions
(P(has-repeat) + label) saved under runs_orbit/<tag>/, so any metric is recomputable and a
failed run is inspectable.

Run: uv run groupavg_rloo.py --n 3 --epochs 6 --K 64 --M 16 --seeds 3
"""

import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MNIST_ROOT = os.environ.get("MNIST_ROOT", os.path.expanduser("~/.cache/orbita/mnist"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NC = 10       # MNIST digit classes; V (used value support) <= NC is the symmetry-size knob

_DP_CACHE = {}
def dp_tables(V):                                         # per-V subset-DP transition tables
    if V not in _DP_CACHE:
        tgt = [[] for _ in range(V)]; src = [[] for _ in range(V)]
        for S in range(1 << V):
            for v in range(V):
                if S & (1 << v):
                    tgt[v].append(S); src[v].append(S ^ (1 << v))
        _DP_CACHE[V] = ([torch.tensor(t) for t in tgt], [torch.tensor(s) for s in src])
    return _DP_CACHE[V]


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class CNN(nn.Module):
    def __init__(self, V=NC):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1); self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64); self.head = nn.Linear(64, V)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2); x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return self.head(F.relu(self.fc1(x.flatten(1))))


def p_all_distinct(p):                                    # p:[B,n,V] -> [B]  (V from p.shape)
    B, n, V = p.shape
    TGT, SRC = dp_tables(V)
    dp = p.new_zeros(B, 1 << V); dp[:, 0] = 1.0
    for t in range(n):
        nd = p.new_zeros(B, 1 << V); pt = p[:, t]
        for v in range(V):
            nd[:, TGT[v].to(p.device)] += dp[:, SRC[v].to(p.device)] * pt[:, v:v + 1]
        dp = nd
    return dp.sum(1)


def load(train):
    from torchvision import datasets                        # lazy: mnlogic_train reuses helpers sans torchvision
    ds = datasets.MNIST(MNIST_ROOT, train=train, download=True)
    x = ((ds.data.float() / 255.0 - 0.1307) / 0.3081).unsqueeze(1)
    return x, ds.targets.long()


def make_sets(y, n, n_sets, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(y), (n_sets, n), generator=g)
    digs = y[idx]
    has_rep = torch.tensor([len(set(r.tolist())) < n for r in digs]).long()
    return idx, has_rep


def make_sets_balanced(y, n, n_sets, seed, V=NC):
    """~50/50 has-repeat vs all-distinct over the first V digit values (needs n <= V)."""
    g = random.Random(seed)
    by_digit = [(y == d).nonzero().flatten() for d in range(V)]
    idx = torch.zeros(n_sets, n, dtype=torch.long); lab = torch.zeros(n_sets, dtype=torch.long)
    for j in range(n_sets):
        if g.random() < 0.5:                                  # all-distinct (needs n <= V)
            digs = g.sample(range(V), n); lab[j] = 0
        else:                                                 # forced repeat (a pair of digit d)
            d = g.randrange(V)
            digs = [d, d] + [g.randrange(V) for _ in range(n - 2)]; g.shuffle(digs); lab[j] = 1
        for k, dd in enumerate(digs):
            pool = by_digit[dd]; idx[j, k] = pool[g.randrange(len(pool))]
    return idx, lab


def gen_sets(y, n, n_sets, seed, balanced, V=NC):
    return make_sets_balanced(y, n, n_sets, seed, V) if balanced else make_sets(y, n, n_sets, seed)


def probs(model, imgs):
    B, n = imgs.shape[:2]
    return F.softmax(model(imgs.reshape(B * n, 1, 28, 28)), 1).reshape(B, n, -1)


# ---- sampling + estimators ----
def sample_worlds(p, K):                                  # p[B,n,10] -> w[B,K,n]
    B, n, _ = p.shape
    w = torch.distributions.Categorical(probs=p).sample((K,))   # [K,B,n]
    return w.permute(1, 0, 2).contiguous()                # [B,K,n]


def world_logq(p, w):                                     # p[B,n,V], w[B,K,n] -> [B,K]
    B, K, n = w.shape; V = p.shape[-1]
    pe = p.unsqueeze(1).expand(B, K, n, V)
    return torch.log(pe.gather(3, w.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)).sum(-1)


def world_logq_multi(p, wr):                              # p[B,n,V], wr[B,K,M,n] -> [B,K,M]
    B, K, M, n = wr.shape; V = p.shape[-1]
    pe = p.view(B, 1, 1, n, V).expand(B, K, M, n, V)
    return torch.log(pe.gather(4, wr.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)).sum(-1)


def has_rep(w):                                           # w[...,n] -> bool[...]
    n = w.shape[-1]
    eq = (w.unsqueeze(-1) == w.unsqueeze(-2)).sum(-1).sum(-1)
    return eq > n


def num_distinct(w):                                      # w[...,n] -> count of distinct values
    n = w.shape[-1]
    eq = w.unsqueeze(-1) == w.unsqueeze(-2)
    earlier = torch.tril(torch.ones(n, n, device=w.device), -1).bool()
    return (~(eq & earlier).any(-1)).sum(-1)


def p_distinct_dist(p):                                   # p[B,n,V] -> [B,n+1] P(#distinct=j), differentiable
    B, n, V = p.shape
    TGT, SRC = dp_tables(V)
    bits = p.new_zeros(V, 1 << V)
    for v in range(V):
        bits[v, TGT[v].to(p.device)] = 1.0
    dp = p.new_zeros(B, 1 << V); dp[:, 0] = 1.0
    for t in range(n):
        pt = p[:, t]; mass = pt @ bits; nd = dp * mass
        for v in range(V):
            nd[:, TGT[v].to(p.device)] = nd[:, TGT[v].to(p.device)] + dp[:, SRC[v].to(p.device)] * pt[:, v:v + 1]
        dp = nd
    popc = torch.tensor([bin(S).count("1") for S in range(1 << V)], device=p.device)
    out = p.new_zeros(B, n + 1)
    for j in range(n + 1):
        out[:, j] = dp[:, (popc == j)].sum(1)
    return out


# task registry: world_label(w)->bool per world ; exact_p1(p)->P(label=1) [B]
TASKS = {
    "hasrep":      (lambda w: has_rep(w),           lambda p: 1 - p_all_distinct(p)),
    "ge3distinct": (lambda w: num_distinct(w) >= 3, lambda p: p_distinct_dist(p)[:, 3:].sum(1)),
}


def make_sets_balanced_task(y, n, n_sets, seed, V, world_label, mult=30):
    """Generic ~50/50-by-task-label sampler (for tasks other than has-a-repeat)."""
    g = torch.Generator().manual_seed(seed)
    pool = torch.cat([(y == d).nonzero().flatten() for d in range(V)])
    cand = pool[torch.randint(0, len(pool), (n_sets * mult, n), generator=g)]
    lab = world_label(y[cand]).long()
    pos, neg = cand[lab == 1], cand[lab == 0]
    k = min(len(pos), len(neg), n_sets // 2)
    idx = torch.cat([pos[:k], neg[:k]]); idx = idx[torch.randperm(len(idx), generator=g)]
    return idx, world_label(y[idx]).long()


def gen_sets_task(y, n, n_sets, seed, balanced, V, task_name, world_label):
    if task_name == "hasrep":                             # original path -> reproduces validated runs
        return gen_sets(y, n, n_sets, seed, balanced, V)
    if balanced:
        return make_sets_balanced_task(y, n, n_sets, seed, V, world_label)
    g = torch.Generator().manual_seed(seed)
    pool = torch.cat([(y == d).nonzero().flatten() for d in range(V)])
    idx = pool[torch.randint(0, len(pool), (n_sets, n), generator=g)]
    return idx, world_label(y[idx]).long()


ORBIT_STAB_A = None   # connsub control: reward is invariant only under S_A x S_{V-A}, not full S_V; when set
                      # to A, restrict the sampled orbit to permutations fixing the terminal set {0..A-1}.


def canonicalize(w, V):
    """Lex-min orbit representative: relabel each world's values by order of first appearance.
    Belief-free symmetry break (a canonicalization / lex-leader convention). w[B,K,n] -> [B,K,n]."""
    B, K, n = w.shape
    wf = w.reshape(B * K, n); N = wf.shape[0]
    ar = torch.arange(N, device=w.device)
    mapping = wf.new_full((N, V), -1); nxt = wf.new_zeros(N); out = torch.empty_like(wf)
    for t in range(n):
        cur = mapping[ar, wf[:, t]]                       # canonical id of this value, or -1 if new
        unseen = cur < 0
        nid = torch.where(unseen, nxt, cur)               # new values take the next free id
        mapping[ar, wf[:, t]] = nid; nxt = nxt + unseen.long(); out[:, t] = nid
    return out.reshape(B, K, n)


def _score(p, w, M, mode="avg"):
    """Score over the reward's symmetry, [B,K]. mode: 'avg' the q-weighted orbit average (deployed OrbitA,
    a sum-product reading); 'pin' the single max-belief relabeling (tropical/hard-pinning); 'canon' the
    lex-min orbit representative (belief-free canonicalization). M=0 gives the vanilla score."""
    if mode == "canon":
        return world_logq(p, canonicalize(w, p.shape[-1]))
    if M == 0:
        return world_logq(p, w)
    dev = w.device; V = p.shape[-1]
    A = ORBIT_STAB_A
    if A is not None and 0 < A < V:                       # orbit = S_A x S_{V-A} (permute terminals and
        perms = torch.stack([torch.cat([torch.randperm(A, device=dev),      # non-terminals separately)
                                        A + torch.randperm(V - A, device=dev)]) for _ in range(M)])
    else:
        perms = torch.stack([torch.randperm(V, device=dev) for _ in range(M)])  # [M,V] full S_V
    perms[0] = torch.arange(V, device=dev)                # anchor identity
    wr = perms[:, w].permute(1, 2, 0, 3).contiguous()     # [B,K,M,n]
    logq_r = world_logq_multi(p, wr)                      # [B,K,M]
    if mode == "pin":                                     # tropical (max,+): keep the single max-belief term
        idx = logq_r.detach().argmax(-1, keepdim=True)    # [B,K,1]
        return logq_r.gather(-1, idx).squeeze(-1)         # [B,K]
    wts = torch.softmax(logq_r.detach(), dim=-1)          # q-weighted orbit posterior
    return (wts * logq_r).sum(-1)                         # [B,K] Rao-Blackwell score


def rloo_loss(p, y, K, M=0, world_label=has_rep, loss_type="nll", mode="avg"):
    """RLOO gradient (M=0 vanilla score, M>0 orbit-averaged score). loss_type:
    'nll'    -> -log p(y|x) via the control-variate form (cf. catlog network.py); default.
    'linear' -> the plain -E[r] surrogate -(advantage * score) (no 1/f_mean control-variate)."""
    w = sample_worlds(p, K)                               # [B,K,n]
    f = (world_label(w).long() == y[:, None]).float()     # [B,K] reward per sample
    f_mean = f.mean(1)                                    # [B]  = P(label==y) estimate
    score = _score(p, w, M, mode)                         # [B,K]
    if loss_type == "linear":
        b = (f.sum(1, keepdim=True) - f) / (K - 1)        # leave-one-out baseline
        adv = (f - b).detach()
        return -(adv * score).mean()
    rloo = (score * (f - f_mean.unsqueeze(1)).detach()).sum(1) / (K - 1)   # [B]
    prob = (f_mean - rloo).detach() + rloo                # value f_mean, gradient through rloo
    return -(prob.clamp_min(1e-8)).log().mean()


def indecater_loss(p, y, K, world_label=has_rep, loss_type="nll"):
    """Faithful IndeCateR (De Smet et al. 2023; catlog network.py::indecater_grads): sum each concept
    over ALL its categories exactly, sample the rest. loss_type 'nll' -> -log of the Rao-Blackwell
    expression (catlog default); 'linear' -> -E[r] surrogate (the expression itself, no -log)."""
    B, n, V = p.shape
    w = sample_worlds(p, K)                               # [B,K,n]
    dev = w.device
    icr = p.new_zeros(B)
    for i in range(n):
        wi = w.unsqueeze(2).repeat(1, 1, V, 1)            # [B,K,V,n]
        wi[:, :, :, i] = torch.arange(V, device=dev).view(1, 1, V)
        r = (world_label(wi).long() == y[:, None, None]).float()      # [B,K,V]
        var_loss = r.mean(1)                              # [B,V]  mean over samples
        icr = icr + (var_loss.detach() * p[:, i, :]).sum(1)           # [B] sum over categories, over dims
    if loss_type == "linear":
        return -icr.mean()
    return -(icr.clamp_min(1e-8)).log().mean()


def _flatgrad(model):
    return torch.cat([g.grad.flatten() for g in model.parameters() if g.grad is not None])


def exact_reward_grad(model, imgs, y, exact_p1=None):
    """Exact NLL gradient -grad log p(y|x): the same objective the (NLL) samplers target, so the
    cosine diagnostic compares like with like."""
    model.zero_grad(set_to_none=True)
    p = probs(model, imgs)
    P1 = (1 - p_all_distinct(p)) if exact_p1 is None else exact_p1(p)   # P(label=1)
    Pc = torch.where(y.bool(), P1, 1 - P1).clamp(1e-6, 1 - 1e-6)        # P(label==y)
    (-(Pc.log()).mean()).backward()                       # NLL
    g = _flatgrad(model); model.zero_grad(set_to_none=True); return g


def grad_diag(model, imgs, y, K, M, T=12, world_label=has_rep, exact_p1=None):
    """Return (grad_std, cos_mean, cos_draw): noise magnitude, estimator-direction alignment to
    the exact gradient, and mean per-draw alignment (SNR). Cosines in [-1,1], higher=better."""
    gex = exact_reward_grad(model, imgs, y, exact_p1); gexn = gex / gex.norm().clamp_min(1e-12)
    draws = []
    for _ in range(T):
        model.zero_grad(set_to_none=True)
        p = probs(model, imgs)
        rloo_loss(p, y, K, M, world_label).backward()
        draws.append(_flatgrad(model))
    model.zero_grad(set_to_none=True)
    D = torch.stack(draws)                                # [T,P]
    gstd = float(D.std(0).mean())
    mg = D.mean(0)
    cos_mean = float(torch.dot(mg / mg.norm().clamp_min(1e-12), gexn))
    cos_draw = float((D / D.norm(dim=1, keepdim=True).clamp_min(1e-12) @ gexn).mean())
    return gstd, cos_mean, cos_draw


def ece(conf, correct, n_bins=15):
    edges = torch.linspace(0, 1, n_bins + 1); e = 0.0
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.any():
            e += m.float().mean() * (conf[m].mean() - correct[m].float().mean()).abs()
    return float(e)


@torch.no_grad()
def evaluate(model, x, y, n, balanced=False, V=NC, n_sets=10000, seed=999, bs=2048,
             task_name="hasrep", world_label=has_rep, exact_p1=None):
    idx, lab = gen_sets_task(y, n, n_sets, seed, balanced, V, task_name, world_label)
    P = []
    for i in range(0, n_sets, bs):
        p = probs(model, x[idx[i:i + bs]].to(DEV))
        P1 = (1 - p_all_distinct(p)) if exact_p1 is None else exact_p1(p)
        P.append(P1.cpu())
    P = torch.cat(P); conf = torch.where(P > 0.5, P, 1 - P); corr = (P > 0.5).long() == lab
    return dict(label_acc=float(corr.float().mean()), label_ece=ece(conf, corr),
                rep_rate=float(lab.float().mean())), P.numpy(), lab.numpy()


@torch.no_grad()
def predict_concepts(model, x, y, n, balanced=False, V=NC, n_sets=10000, seed=999, bs=2048,
                     task_name="hasrep", world_label=has_rep):
    """Additive per-instance dump: per-CONCEPT distributions + predicted/true labels + TRUE DIGITS,
    for the SAME test sets evaluate() scores (regenerated deterministically from the same seed)."""
    idx, lab = gen_sets_task(y, n, n_sets, seed, balanced, V, task_name, world_label)
    CP, PL = [], []
    for i in range(0, n_sets, bs):
        p = probs(model, x[idx[i:i + bs]].to(DEV))
        CP.append(p.cpu()); PL.append(world_label(p.argmax(-1)).long().cpu())
    cp = torch.cat(CP); pl = torch.cat(PL)
    return cp.half().numpy(), pl.numpy(), lab.numpy(), y[idx].numpy()


def train(method, x, y, n, epochs, seed, K, M, logdir, balanced=False, beta=0.0, anneal=False,
          V=NC, n_sets=30000, lr=1e-3, bs=128, task_name="hasrep", world_label=has_rep, exact_p1=None,
          xte=None, yte=None, eval_every=0, loss_type="nll", xval=None, yval=None, patience=0):
    set_seed(seed); model = CNN(V).to(DEV); opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx, lab = gen_sets_task(y, n, n_sets, seed, balanced, V, task_name, world_label)
    logf = os.path.join(logdir, f"{method}_seed{seed}.log"); open(logf, "w").close()
    best_val = -1.0; best_state = None; since = 0        # early stopping: select the best-val model
    for ep in range(epochs):
        cur_beta = beta * (1 - ep / max(epochs - 1, 1)) if anneal else beta   # linear decay to 0
        model.train(); perm = torch.randperm(n_sets); t0 = time.time(); tot = 0.0; nb = 0
        for i in range(0, n_sets, bs):
            b = perm[i:i + bs]; imgs = x[idx[b]].to(DEV); yb = lab[b].to(DEV)
            p = probs(model, imgs)
            if method == "exact":
                P1 = (1 - p_all_distinct(p)) if exact_p1 is None else exact_p1(p)
                Prep = P1.clamp(1e-6, 1 - 1e-6)
                loss = F.binary_cross_entropy(Prep, yb.float())
            else:
                if method == "indecater":
                    loss = indecater_loss(p, yb, K, world_label, loss_type)
                else:
                    loss = rloo_loss(p, yb, K, M if method == "rloo_orbit" else 0, world_label, loss_type)
                if cur_beta > 0:                              # entropy bonus: fight policy collapse
                    H = -(p.clamp_min(1e-9).log() * p).sum(-1).mean()
                    loss = loss - cur_beta * H
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss); nb += 1
        # diagnostics on a fixed batch (only for the RLOO variants; grad_diag uses the RLOO estimator)
        gsd = 0.0; cos_mean = 1.0; cos_draw = 1.0
        if method in ("rloo", "rloo_orbit"):
            fb = perm[:bs]
            gsd, cos_mean, cos_draw = grad_diag(model, x[idx[fb]].to(DEV), lab[fb].to(DEV),
                                                K, M if method == "rloo_orbit" else 0,
                                                world_label=world_label, exact_p1=exact_p1)
        v_acc = t_acc = None                             # proper protocol: select on val, report test
        if eval_every and xte is not None and ((ep + 1) % eval_every == 0 or ep == epochs - 1):
            model.eval()
            if xval is not None:
                rv, _, _ = evaluate(model, xval, yval, n, balanced=balanced, V=V,
                                    task_name=task_name, world_label=world_label, exact_p1=exact_p1)
                v_acc = rv["label_acc"]
            rt, _, _ = evaluate(model, xte, yte, n, balanced=balanced, V=V,
                                task_name=task_name, world_label=world_label, exact_p1=exact_p1)
            t_acc = rt["label_acc"]; model.train()
            if v_acc is not None:                         # track best-val model for early stopping
                if v_acc > best_val + 1e-4:
                    best_val = v_acc; since = 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    since += 1
        with open(logf, "a") as f:
            f.write(f"epoch {ep}\tloss {tot / nb:.5f}\tgrad_std {gsd:.4e}\tcos_mean {cos_mean:.4f}"
                    + (f"\tval_acc {v_acc:.4f}" if v_acc is not None else "")
                    + (f"\ttest_acc {t_acc:.4f}" if t_acc is not None else "")
                    + f"\ttime_s {time.time() - t0:.1f}\n")
        if patience and since >= patience:                # stop after patience epochs w/o val gain
            break
    if best_state is not None:                            # report/evaluate the best-val model, not the last
        model.load_state_dict(best_state)
    model.eval(); return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3); ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--K", type=int, default=64); ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--n_sets", type=int, default=30000)
    ap.add_argument("--V", type=int, default=NC, help="value support (|G|=V!); symmetry-size knob, n<=V")
    ap.add_argument("--balanced", action="store_true", help="~50/50 has-repeat sampling")
    ap.add_argument("--beta", type=float, default=0.0, help="entropy bonus weight (anti-collapse)")
    ap.add_argument("--anneal", action="store_true", help="linearly decay beta to 0 over epochs")
    ap.add_argument("--methods", default="exact,rloo,rloo_orbit", help="comma list of estimators to run")
    ap.add_argument("--task", default="hasrep", choices=list(TASKS), help="reward task (S_V-invariant)")
    ap.add_argument("--lr", type=float, default=1e-3, help="learning rate (tune per method for fairness)")
    ap.add_argument("--loss", default="nll", choices=["nll","linear"], help="objective for samplers")
    ap.add_argument("--eval_every", type=int, default=5, help="held-out eval every N epochs (learning curve; default-on so every run logs its training evolution)")
    ap.add_argument("--outdir", default="runs_orbit")
    ap.add_argument("--seed", type=int, default=-1, help="single seed for Slurm arrays; -1 = loop over --seeds")
    ap.add_argument("--patience", type=int, default=0, help="early-stopping patience on val (0 = off, run full --epochs)")
    args = ap.parse_args()
    world_label, exact_p1 = TASKS[args.task]
    tag = (f"{args.task}_" if args.task != "hasrep" else "") + \
          f"n{args.n}_K{args.K}_M{args.M}" + (f"_V{args.V}" if args.V != NC else "") + \
          ("_bal" if args.balanced else "") + \
          (f"_b{args.beta:g}" + ("anneal" if args.anneal else "") if args.beta > 0 else "") + \
          (f"_lr{args.lr:g}" if args.lr != 1e-3 else "") + (f"_{args.loss}" if args.loss != "nll" else "")
    outdir = os.path.join(args.outdir, tag); logdir = os.path.join(outdir, "logs")
    preddir = os.path.join(outdir, "preds"); os.makedirs(logdir, exist_ok=True); os.makedirs(preddir, exist_ok=True)
    print(f"device={DEV} n={args.n} K={args.K} M={args.M} seeds={args.seeds} out={outdir}")

    xtr, ytr = load(True); xte, yte = load(False)
    xval, yval = xtr[50000:], ytr[50000:]; xtr, ytr = xtr[:50000], ytr[:50000]   # held-out val pool
    methods = args.methods.split(",")
    summ = {m: [] for m in methods}
    seed_list = [args.seed] if args.seed >= 0 else list(range(args.seeds))
    for s in seed_list:
        for m in methods:
            model = train(m, xtr, ytr, args.n, args.epochs, s, args.K, args.M, logdir,
                          balanced=args.balanced, beta=args.beta, anneal=args.anneal, V=args.V,
                          n_sets=args.n_sets, lr=args.lr, task_name=args.task, world_label=world_label, exact_p1=exact_p1,
                          xte=xte, yte=yte, eval_every=args.eval_every, loss_type=args.loss,
                          xval=xval, yval=yval, patience=args.patience)
            r, P, lab = evaluate(model, xte, yte, args.n, balanced=args.balanced, V=args.V,
                                 task_name=args.task, world_label=world_label, exact_p1=exact_p1)
            cp, pl, tl, tc = predict_concepts(model, xte, yte, args.n, balanced=args.balanced, V=args.V,
                                              task_name=args.task, world_label=world_label)
            np.savez_compressed(os.path.join(preddir, f"{m}_seed{s}.npz"), p_hasrep=P, label=lab,
                                concept_probs=cp, pred_label=pl, true_label=tl, true_concepts=tc)
            torch.save(model.state_dict(), os.path.join(preddir, f"{m}_seed{s}_best.pt"))   # checkpoint at same preds point
            summ[m].append(r)
    print(f"\n=== has-a-repeat n={args.n} beta={args.beta} | acc[0,1] up, ECE[0,1] down "
          f"(rep-rate {summ[methods[0]][0]['rep_rate']:.3f}) ===")
    out = {}
    for m in methods:
        acc = float(np.mean([r["label_acc"] for r in summ[m]]))
        ecev = float(np.mean([r["label_ece"] for r in summ[m]]))
        print(f"  {m:<11} label-acc {acc:.3f}  label-ECE {ecev:.3f}")
        out[m] = dict(label_acc=acc, label_ece=ecev)
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"predictions+logs under {outdir}")


if __name__ == "__main__":
    main()
