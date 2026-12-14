"""
Graph-connectivity NeSy task (branch orbit-vs-indecater-scale): the graph escape from the
dense+expensive+symmetric tension.

Concepts define a GRAPH, not a flat tuple: 2m MNIST digit images are read as m edges over V nodes
(each image is a node-id in {0..V-1}; a pair of images is an edge). Label y=1 iff the graph is
CONNECTED (every node reachable from every other). phi is invariant under S_V VERTEX RELABELING
(renaming nodes preserves connectivity), so this reuses the exact S_V orbit machinery from has-a-repeat
-- only phi and data-gen change. Unlike has-a-repeat, exact marginalization (network reliability) is
#P-hard, so there is no cheap exact-WMC baseline: sampling is genuinely forced.

This is the pipeline-validation build; colorability (NP-hard per-world solve) is the follow-up that adds
the expensive-per-world property. Reuses groupavg_rloo CNN + estimators; proper val/test.
"""
import argparse, os, random, re, itertools
import time
import numpy as np
import torch

import groupavg_rloo
from groupavg_rloo import CNN, rloo_loss, indecater_loss, load, set_seed, probs, DEV

V, M_EDGES = 6, 7                                         # nodes, edges (n = 2*M_EDGES concept items)


def connected(w):                                        # w[...,2m] node-ids in {0..V-1} -> bool[...]
    lead = w.shape[:-1]
    e = w.reshape(-1, M_EDGES, 2)                         # [N,m,2]
    N = e.shape[0]
    A = torch.zeros(N, V, V, device=w.device)
    idx = torch.arange(N, device=w.device).unsqueeze(1)  # [N,1]
    u, v = e[..., 0], e[..., 1]                           # [N,m]
    A[idx, u, v] = 1.0; A[idx, v, u] = 1.0
    A = A + torch.eye(V, device=w.device)                # self-loops
    R = (A > 0).float()
    for _ in range(int(np.ceil(np.log2(V))) + 1):        # transitive closure by repeated squaring
        R = (R @ R > 0).float()
    conn = (R.sum(-1) == V).all(-1)                      # every node reaches all V
    return conn.reshape(lead)


# ---- Hamiltonicity: does the induced graph have a Hamiltonian cycle? Globally-coupled (like connectivity,
# so large within-orbit variance) AND NP-hard per world (the expensive-program candidate for the cost axis).
# S_V-invariant. Checked by Held-Karp bitmask DP (O(2^V V^2), memory-safe), which scales to V=10 where the
# (V-1)!/2 cycle enumeration would not; a real SAT/CSP solver is the intended per-world program at scale.
def has_hamiltonian_cycle(w):                            # w[...,2m] node-ids -> bool[...]
    lead = w.shape[:-1]
    e = w.reshape(-1, M_EDGES, 2); N = e.shape[0]; dev = w.device
    A = torch.zeros(N, V, V, device=dev)
    ix = torch.arange(N, device=dev).unsqueeze(1)
    u, vv = e[..., 0], e[..., 1]
    A[ix, u, vv] = 1.0; A[ix, vv, u] = 1.0
    adj = A > 0                                          # [N,V,V] bool (undirected, no self-loops used)
    FULL = (1 << V) - 1
    # dp[:,S,j] = a simple path from vertex 0 covering exactly the vertex set S and ending at j (0,j in S)
    dp = torch.zeros(N, 1 << V, V, dtype=torch.bool, device=dev)
    dp[:, 1, 0] = True                                   # base: subset {0}, ends at 0
    for S in range(1, 1 << V):
        if not (S & 1):                                  # every Hamiltonian path here starts at vertex 0
            continue
        for j in range(1, V):                            # paths end at j != 0
            if not (S >> j) & 1:
                continue
            prev = S ^ (1 << j)                          # subset before adding j
            dp[:, S, j] = (dp[:, prev, :] & adj[:, :, j]).any(-1)
    ham = (dp[:, FULL, 1:] & adj[:, 1:, 0]).any(-1)      # close the cycle j->0 for some j
    return ham.reshape(lead)

def _is_ham_py(edges, V):                                # backtracking Hamiltonian-cycle check (dataset gen)
    adj = [[False] * V for _ in range(V)]
    for a, b in edges: adj[a][b] = adj[b][a] = True
    used = [False] * V; used[0] = True; path = [0]
    def dfs(x):
        if len(path) == V: return adj[x][0]
        for y in range(V):
            if not used[y] and adj[x][y]:
                used[y] = True; path.append(y)
                if dfs(y): return True
                path.pop(); used[y] = False
        return False
    return dfs(0)

def gen_ham_sets(ypool, n_sets, seed):
    """Balanced Hamiltonian/non-Hamiltonian graphs (rejection-sampled negatives keep the property global)."""
    rng = random.Random(seed)
    by_digit = [(ypool == d).nonzero().flatten() for d in range(V)]
    n = 2 * M_EDGES
    idx = torch.zeros(n_sets, n, dtype=torch.long); lab = torch.zeros(n_sets, dtype=torch.long)
    for j in range(n_sets):
        if rng.random() < 0.5:                           # HAMILTONIAN: random cycle + extra edges
            perm = list(range(V)); rng.shuffle(perm)
            edges = [(perm[i], perm[(i + 1) % V]) for i in range(V)]
            while len(edges) < M_EDGES:
                a, b = rng.randrange(V), rng.randrange(V)
                if a != b: edges.append((a, b))
            lab[j] = 1
        else:                                            # NON-HAMILTONIAN: random edges, reject if Ham
            while True:
                edges = []
                while len(edges) < M_EDGES:
                    a, b = rng.randrange(V), rng.randrange(V)
                    if a != b: edges.append((a, b))
                if not _is_ham_py(edges, V): break
            lab[j] = 0
        flat = [x for e in edges for x in e]
        for c, d in enumerate(flat):
            pool = by_digit[d]; idx[j, c] = pool[rng.randrange(len(pool))]
    return idx, lab


_COLORINGS = None
def _colorings(dev):                                     # all 3^V colorings [3^V, V]
    global _COLORINGS
    if _COLORINGS is None:
        import itertools
        _COLORINGS = torch.tensor(list(itertools.product(range(3), repeat=V)))
    return _COLORINGS.to(dev)


def is_3colorable(w):                                    # w[...,2m] -> bool[...] (NP-hard property; exact via enum)
    lead = w.shape[:-1]
    e = w.reshape(-1, M_EDGES, 2); N = e.shape[0]
    A = torch.zeros(N, V, V, device=w.device)
    idx = torch.arange(N, device=w.device).unsqueeze(1)
    A[idx, e[..., 0], e[..., 1]] = 1.0; A[idx, e[..., 1], e[..., 0]] = 1.0   # no self-loops added
    C = _colorings(w.device)                             # [nc, V]
    same = (C.unsqueeze(2) == C.unsqueeze(1)).float()    # [nc, V, V]
    mono = torch.einsum('nij,cij->nc', A, same)          # [N, nc] monochromatic-edge count
    return (mono == 0).any(1).reshape(lead)              # exists a proper 3-coloring


def gen_color_sets(ypool, n_sets, seed):
    """Balanced 3-colorable / non-3-colorable graphs; y=0 embeds a K4 (needs 4 colors). m>=6 required."""
    rng = random.Random(seed)
    by_digit = [(ypool == d).nonzero().flatten() for d in range(V)]
    n = 2 * M_EDGES
    idx = torch.zeros(n_sets, n, dtype=torch.long); lab = torch.zeros(n_sets, dtype=torch.long)
    for j in range(n_sets):
        if rng.random() < 0.5:                           # 3-COLORABLE: edges only between diff-colored nodes
            col = [i % 3 for i in range(V)]; rng.shuffle(col)
            cross = [(a, b) for a in range(V) for b in range(a + 1, V) if col[a] != col[b]]
            edges = rng.sample(cross, M_EDGES); lab[j] = 1
        else:                                            # NON-3-COLORABLE: embed a K4 + extra edges
            q = rng.sample(range(V), 4)
            edges = [(q[a], q[b]) for a in range(4) for b in range(a + 1, 4)]     # K4 = 6 edges
            while len(edges) < M_EDGES:
                a, b = rng.randrange(V), rng.randrange(V)
                if a != b: edges.append((a, b))
            lab[j] = 0
        flat = [x for e in edges for x in e]
        for c, d in enumerate(flat):
            pool = by_digit[d]; idx[j, c] = pool[rng.randrange(len(pool))]
    return idx, lab


def gen_conn_sets(ypool, n_sets, seed):
    """Balanced connected/disconnected graphs; concepts are MNIST image indices for the endpoint digits."""
    rng = random.Random(seed)
    by_digit = [(ypool == d).nonzero().flatten() for d in range(V)]
    n = 2 * M_EDGES
    idx = torch.zeros(n_sets, n, dtype=torch.long); lab = torch.zeros(n_sets, dtype=torch.long)
    for j in range(n_sets):
        if rng.random() < 0.5:                           # CONNECTED: spanning tree + extra edges
            perm = list(range(V)); rng.shuffle(perm)
            edges = [(perm[i], perm[rng.randrange(i)]) for i in range(1, V)]     # random tree
            while len(edges) < M_EDGES:
                a, b = rng.randrange(V), rng.randrange(V)
                if a != b: edges.append((a, b))
            lab[j] = 1
        else:                                            # DISCONNECTED: isolate a nonempty subset
            k = rng.randint(1, V - 1); part = set(rng.sample(range(V), k))
            edges = []
            while len(edges) < M_EDGES:
                a, b = rng.randrange(V), rng.randrange(V)
                if a != b and ((a in part) == (b in part)): edges.append((a, b))   # only within a side
            lab[j] = 0
        flat = [x for e in edges for x in e]
        for c, d in enumerate(flat):
            pool = by_digit[d]; idx[j, c] = pool[rng.randrange(len(pool))]
    return idx, lab


# ---- reachability within L hops (all-pairs diameter <= L): the tunable locality knob ----
# S_V-invariant (renaming nodes preserves distances). Uses ALL-PAIRS reach (not s-t) so the full S_V
# symmetry is preserved; s-t with labeled endpoints would only be invariant under the stabilizer S_{V-2}.
def reachable_within_factory(L):
    def reachable_within(w):
        lead = w.shape[:-1]
        e = w.reshape(-1, M_EDGES, 2); N = e.shape[0]
        A = torch.zeros(N, V, V, device=w.device)
        idx = torch.arange(N, device=w.device).unsqueeze(1)
        u, v = e[..., 0], e[..., 1]
        A[idx, u, v] = 1.0; A[idx, v, u] = 1.0
        A = (A + torch.eye(V, device=w.device) > 0).float()   # within 1 hop (incl. self)
        R = A.clone()
        for _ in range(L - 1):                                # extend reach to <= L hops
            R = (R @ A > 0).float()
        reach = (R.sum(-1) == V).all(-1)                      # every node reaches all within L
        return reach.reshape(lead)
    return reachable_within


def gen_reach_factory(L):
    """Balanced diameter<=L / >L graphs. Hub candidates enrich positives (diam 2); random enrich negatives;
    each candidate is labeled by the true reward and rejection-sampled into balanced buckets."""
    reward = reachable_within_factory(L)
    def gen(ypool, n_sets, seed):
        rng = random.Random(seed)
        by_digit = [(ypool == d).nonzero().flatten() for d in range(V)]
        n = 2 * M_EDGES; want = n_sets // 2
        pos, neg, rounds = [], [], 0
        while (len(pos) < want or len(neg) < want) and rounds < 200:
            rounds += 1; cand = []
            for _ in range(max(2000, n_sets)):
                if rng.random() < 0.5:                        # hub: star from a center -> diameter 2
                    c = rng.randrange(V); others = [x for x in range(V) if x != c]
                    edges = [(c, rng.choice(others)) for _ in range(M_EDGES)]
                    for i, o in enumerate(others):
                        edges[i % M_EDGES] = (c, o)            # ensure every node is covered
                else:                                         # random -> mostly larger diameter / disconnected
                    edges = [(rng.randrange(V), rng.randrange(V)) for _ in range(M_EDGES)]
                cand.append([x for e in edges for x in e])
            lab = reward(torch.tensor(cand))
            for k in range(len(cand)):
                buck = pos if int(lab[k]) == 1 else neg
                if len(buck) < want: buck.append(cand[k])
        allw = [(w, 1) for w in pos[:want]] + [(w, 0) for w in neg[:want]]
        rng.shuffle(allw)
        idx = torch.zeros(len(allw), n, dtype=torch.long); labo = torch.zeros(len(allw), dtype=torch.long)
        for j, (w, y) in enumerate(allw):
            labo[j] = y
            for c, d in enumerate(w):
                pool = by_digit[d]; idx[j, c] = pool[rng.randrange(len(pool))]
        return idx, labo
    return gen


# ---- bipartiteness (2-colorability): global, S_V-invariant, poly-time; non-bipartite iff an odd cycle ----
_COL2 = None
def _colorings2(dev):
    global _COL2
    if _COL2 is None:
        import itertools
        _COL2 = torch.tensor(list(itertools.product(range(2), repeat=V)))
    return _COL2.to(dev)


def is_2colorable(w):
    lead = w.shape[:-1]
    e = w.reshape(-1, M_EDGES, 2); N = e.shape[0]
    A = torch.zeros(N, V, V, device=w.device)
    idx = torch.arange(N, device=w.device).unsqueeze(1)
    A[idx, e[..., 0], e[..., 1]] = 1.0; A[idx, e[..., 1], e[..., 0]] = 1.0
    C = _colorings2(w.device)
    same = (C.unsqueeze(2) == C.unsqueeze(1)).float()
    mono = torch.einsum('nij,cij->nc', A, same)
    return (mono == 0).any(1).reshape(lead)                   # exists a proper 2-coloring


def gen_2col_sets(ypool, n_sets, seed):
    """Balanced bipartite / non-bipartite; y=0 embeds a triangle (odd cycle -> never 2-colorable)."""
    rng = random.Random(seed)
    by_digit = [(ypool == d).nonzero().flatten() for d in range(V)]
    n = 2 * M_EDGES
    idx = torch.zeros(n_sets, n, dtype=torch.long); lab = torch.zeros(n_sets, dtype=torch.long)
    for j in range(n_sets):
        if rng.random() < 0.5:                                # BIPARTITE: 2-color, only cross edges
            col = [i % 2 for i in range(V)]; rng.shuffle(col)
            cross = [(a, b) for a in range(V) for b in range(a + 1, V) if col[a] != col[b]]
            edges = rng.sample(cross, min(M_EDGES, len(cross)))
            while len(edges) < M_EDGES: edges.append(rng.choice(cross))
            lab[j] = 1
        else:                                                 # NON-bipartite: embed a triangle + extra edges
            q = rng.sample(range(V), 3)
            edges = [(q[0], q[1]), (q[1], q[2]), (q[0], q[2])]
            while len(edges) < M_EDGES:
                a, b = rng.randrange(V), rng.randrange(V)
                if a != b: edges.append((a, b))
            lab[j] = 0
        flat = [x for e in edges for x in e]
        for c, d in enumerate(flat):
            pool = by_digit[d]; idx[j, c] = pool[rng.randrange(len(pool))]
    return idx, lab


# ---- k-terminal connectivity: SYMMETRY-ISOLATION CONTROL. Reward = the A terminal nodes {0..A-1} are
# mutually connected. Invariant under S_A x S_{V-A} (perms fixing the terminal set), NOT full S_V. Sweeping A
# at FIXED V=10 varies the shortcut symmetry (effective ~ max(A,V-A)!) while holding the concept space (V
# classes) and task type (global connectivity) fixed -- so if baselines improve as symmetry shrinks, the
# collapse is driven by symmetry size, not by V-as-difficulty. A=V recovers full connectivity (S_V).
def connsub_factory(A):
    def connsub(w):
        lead = w.shape[:-1]
        e = w.reshape(-1, M_EDGES, 2); N = e.shape[0]
        Adj = torch.zeros(N, V, V, device=w.device)
        idx = torch.arange(N, device=w.device).unsqueeze(1)
        u, v = e[..., 0], e[..., 1]
        Adj[idx, u, v] = 1.0; Adj[idx, v, u] = 1.0
        R = (Adj + torch.eye(V, device=w.device) > 0).float()
        for _ in range(int(np.ceil(np.log2(V))) + 1):
            R = (R @ R > 0).float()
        term = R[:, :A, :A]                                  # reachability among the A terminals (ids 0..A-1)
        conn = (term == 1).all(-1).all(-1)                   # all terminals mutually connected
        return conn.reshape(lead)
    return connsub


def gen_connsub_factory(A):
    reward = connsub_factory(A)
    def gen(ypool, n_sets, seed):
        rng = random.Random(seed)
        by_digit = [(ypool == d).nonzero().flatten() for d in range(V)]
        n = 2 * M_EDGES; want = n_sets // 2
        pos, neg, rounds = [], [], 0
        while (len(pos) < want or len(neg) < want) and rounds < 200:
            rounds += 1; cand = []
            for _ in range(max(2000, n_sets)):
                if rng.random() < 0.5:                       # connected graph -> terminals likely connected
                    perm = list(range(V)); rng.shuffle(perm)
                    edges = [(perm[i], perm[rng.randrange(i)]) for i in range(1, V)]
                    while len(edges) < M_EDGES:
                        a, b = rng.randrange(V), rng.randrange(V)
                        if a != b: edges.append((a, b))
                else:                                        # split graph -> terminals likely separated
                    k = rng.randint(1, V - 1); part = set(rng.sample(range(V), k)); edges = []
                    while len(edges) < M_EDGES:
                        a, b = rng.randrange(V), rng.randrange(V)
                        if a != b and ((a in part) == (b in part)): edges.append((a, b))
                cand.append([x for ee in edges for x in ee])
            lab = reward(torch.tensor(cand))
            for kk in range(len(cand)):
                buck = pos if int(lab[kk]) == 1 else neg
                if len(buck) < want: buck.append(cand[kk])
        allw = [(x, 1) for x in pos[:want]] + [(x, 0) for x in neg[:want]]
        rng.shuffle(allw)
        idx = torch.zeros(len(allw), n, dtype=torch.long); labo = torch.zeros(len(allw), dtype=torch.long)
        for j, (x, y) in enumerate(allw):
            labo[j] = y
            for c, d in enumerate(x):
                pool = by_digit[d]; idx[j, c] = pool[rng.randrange(len(pool))]
        return idx, labo
    return gen


@torch.no_grad()
def eval_acc(model, imgs, idx, lab, reward_fn, bs=512):
    model.eval(); correct = 0
    for i in range(0, len(idx), bs):
        p = probs(model, imgs[idx[i:i + bs]].to(DEV))
        pred = reward_fn(p.argmax(-1)).long().cpu()
        correct += (pred == lab[i:i + bs]).sum().item()
    model.train(); return correct / len(idx)


@torch.no_grad()
def predict(model, imgs, idx, reward_fn, bs=512):        # per-instance concept probs + predicted label
    model.eval(); ps, pl = [], []
    for i in range(0, len(idx), bs):
        p = probs(model, imgs[idx[i:i + bs]].to(DEV))
        ps.append(p.cpu()); pl.append(reward_fn(p.argmax(-1)).long().cpu())
    model.train(); return torch.cat(ps), torch.cat(pl)


def run(method, K, M, epochs, seed, lr, bs, loss_type, xtr, ytr, xte, yte, xval, yval, logf, n_sets,
        beta=0.0, patience=120, reward_fn=connected, gen_fn=None):
    set_seed(seed)
    tr_idx, tr_lab = gen_fn(ytr, n_sets, seed)
    va_idx, va_lab = gen_fn(yval, 4000, seed + 777)
    te_idx, te_lab = gen_fn(yte, 4000, 424242)
    model = CNN(V=V).to(DEV); opt = torch.optim.Adam(model.parameters(), lr=lr)
    open(logf, "w").close()
    best_val, since = -1.0, 0                             # early stopping: patience epochs w/o val improvement
    cuda = str(DEV).startswith("cuda")                    # DEV is a string ("cuda"/"cpu"), not a device
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n_sets)
        if cuda:
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        t0 = time.time()                                  # T5: time the training step only (not eval)
        for i in range(0, n_sets, bs):
            b = tr_idx[perm[i:i + bs]]; yb = tr_lab[perm[i:i + bs]].to(DEV)
            p = probs(model, xtr[b].to(DEV))
            loss = indecater_loss(p, yb, K, reward_fn, loss_type) if method == "indecater" \
                else rloo_loss(p, yb, K, M if method == "orbit" else 0, reward_fn, loss_type)
            if beta > 0:                                  # optional entropy regularization, separate from Algorithm 1
                H = -(p * p.clamp_min(1e-12).log()).sum(-1).mean()
                loss = loss - beta * H
            opt.zero_grad(); loss.backward(); opt.step()
        if cuda:
            torch.cuda.synchronize(DEV)
        ep_time = time.time() - t0                        # wall-clock of the epoch's training pass
        peak_mb = (torch.cuda.max_memory_allocated() / 1e6) if cuda else float("nan")
        va = eval_acc(model, xval, va_idx, va_lab, reward_fn); te = eval_acc(model, xte, te_idx, te_lab, reward_fn)
        with open(logf, "a") as f:
            f.write(f"epoch {ep}\tloss {float(loss):.4f}\tval_acc {va:.4f}\ttest_acc {te:.4f}"
                    f"\tep_time {ep_time:.3f}\tpeak_mb {peak_mb:.0f}\n")
        if va > best_val + 1e-4:                           # new best: dump raw test predictions at this epoch
            best_val, since = va, 0
            cp, pl = predict(model, xte, te_idx, reward_fn)
            np.savez_compressed(logf[:-4] + "_preds.npz", concept_probs=cp.half().numpy(),
                                pred_label=pl.numpy(), true_label=te_lab.numpy(),
                                true_concepts=yte[te_idx].numpy(), epoch=ep)
            torch.save(model.state_dict(), logf[:-4] + "_best.pt")   # checkpoint at same best-val point
        else:
            since += 1
        if since >= patience: break                       # stop only after a long val plateau
    rows = [(float(re.search(r'val_acc ([0-9.]+)', l).group(1)),
             float(re.search(r'test_acc ([0-9.]+)', l).group(1))) for l in open(logf)]
    return rows[int(np.argmax([r[0] for r in rows]))][1]


def main():
    from run_record import record
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="orbit",
                    choices=["rloo", "indecater", "orbit"])
    ap.add_argument("--K", type=int, default=8); ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1000); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--patience", type=int, default=120)
    ap.add_argument("--seed", type=int, default=-1, help="single seed for Slurm arrays; -1 = loop --seeds")
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--loss", default="nll", choices=["nll", "linear"])
    ap.add_argument("--n_sets", type=int, default=8000); ap.add_argument("--outdir", default="runs_graph")
    ap.add_argument("--misspec_G", action="store_true", help="OrbitA averages over full S_V (overgroup) on connsub: misspecification test")
    ap.add_argument("--beta", type=float, default=0.0, help="entropy stabilizer coefficient")
    ap.add_argument("--task", default="conn", choices=["conn", "col3", "reach", "bip", "connsub", "ham"],
                    help="conn=connectivity, col3=3-colorability, reach=diameter<=L, bip=bipartiteness, "
                         "connsub=A-terminal connectivity (symmetry-isolation control)")
    ap.add_argument("--V", type=int, default=6, help="number of graph nodes (symmetry group S_V)")
    ap.add_argument("--m_edges", type=int, default=7, help="number of edges (concept items = 2*m_edges)")
    ap.add_argument("--L", type=int, default=3, help="hop bound for --task reach (all-pairs diameter <= L)")
    ap.add_argument("--A", type=int, default=6, help="number of labeled terminals for --task connsub")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    global V, M_EDGES
    V, M_EDGES = args.V, args.m_edges                        # parameterize node/edge count (V-sweep)
    # OrbitA orbit = S_A x S_{V-A} for connsub; --misspec_G forces the full S_V overgroup (not a reward
    # symmetry of connsub), which breaks orbit-constancy and biases the estimator: the misspecification test.
    # Section 5 and Algorithm 1, line 3. Preserve terminal membership unless testing a misspecified group.
    groupavg_rloo.ORBIT_STAB_A = (args.A if (args.task == "connsub" and not args.misspec_G) else None)
    reward_fn = {"conn": connected, "col3": is_3colorable, "bip": is_2colorable, "ham": has_hamiltonian_cycle,
                 "reach": reachable_within_factory(args.L), "connsub": connsub_factory(args.A)}[args.task]
    gen_fn = {"conn": gen_conn_sets, "col3": gen_color_sets, "bip": gen_2col_sets, "ham": gen_ham_sets,
              "reach": gen_reach_factory(args.L), "connsub": gen_connsub_factory(args.A)}[args.task]
    xtr, ytr = load(True); xte, yte = load(False)
    xval, yval = xtr[50000:], ytr[50000:]; xtr, ytr = xtr[:50000], ytr[:50000]
    print(f"GRAPH task={args.task} V={V} m={M_EDGES} method={args.method} K={args.K} loss={args.loss} device={DEV}")
    accs = []
    for s in ([args.seed] if args.seed >= 0 else range(args.seeds)):
        logf = os.path.join(args.outdir, f"{args.task}_{args.method}_K{args.K}_{args.loss}_b{args.beta:g}_seed{s}.log")
        record(args, logf, args.method, s, "best validation accuracy")
        acc = run(args.method, args.K, args.M, args.epochs, s, args.lr, args.bs, args.loss,
                  xtr, ytr, xte, yte, xval, yval, logf, args.n_sets, args.beta, args.patience,
                  reward_fn=reward_fn, gen_fn=gen_fn)
        accs.append(acc); print(f"  seed{s} test@bestval {acc:.3f}", flush=True)
    print(f"== {args.method} K={args.K} loss={args.loss}: test {np.mean(accs):.3f}+-{np.std(accs):.3f} ==")


if __name__ == "__main__":
    main()
