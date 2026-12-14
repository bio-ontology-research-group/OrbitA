"""
Visual 4x4 Sudoku: the complex, huge-concept-space test where "just use larger K" fails.

Input: 16 MNIST-digit images (the cells of a 4x4 grid), digits in {0,1,2,3}. Concepts: the 16 cell
values. Label y=1 iff the grid is a valid 4x4 Sudoku (every row, column and 2x2 box holds all four
values). Reward phi(w)=[valid] is G-invariant under S_4 DIGIT RELABELING (|G|=24) -- relabeling the four
symbols preserves validity -- so this reuses the exact S_V orbit machinery from has-a-repeat, but on a
4^16 (~4 billion) concept space where exact inference is intractable and no feasible K covers the space.

Reuses groupavg_rloo's CNN + estimators (rloo/indecater/orbit, --loss nll|linear). Proper val/test:
select the epoch by validation, report test. Compares vanilla RLOO / IndeCateR / orbit at small K.
"""
import argparse, os, random, time
import numpy as np
import torch

from groupavg_rloo import CNN, rloo_loss, indecater_loss, load, set_seed, probs, DEV

N, V = 16, 4                                              # 4x4 grid, 4 symbols


def sudoku_valid(w):                                     # w[...,16] in {0..3} -> bool[...]
    shape = w.shape[:-1]
    g = w.reshape(-1, 4, 4)                               # [N,4,4]
    def ok(groups):                                      # [N,4,4] -> [N] every group all-distinct
        s = groups.sort(-1).values
        return (s[..., 1:] != s[..., :-1]).all(-1).all(-1)
    rows = g
    cols = g.transpose(1, 2)
    boxes = g.reshape(-1, 2, 2, 2, 2).permute(0, 1, 3, 2, 4).reshape(-1, 4, 4)   # four 2x2 boxes
    return (ok(rows) & ok(cols) & ok(boxes)).reshape(shape)


def gen_valid_grid(rng):                                 # backtracking; returns 16 values (row-major)
    g = -np.ones((4, 4), dtype=int)
    def partial_ok(r, c, v):
        if v in g[r, :]: return False
        if v in g[:, c]: return False
        br, bc = 2 * (r // 2), 2 * (c // 2)
        if v in g[br:br + 2, bc:bc + 2]: return False
        return True
    def fill(pos):
        if pos == 16: return True
        r, c = divmod(pos, 4)
        vals = list(range(4)); rng.shuffle(vals)
        for v in vals:
            if partial_ok(r, c, v):
                g[r, c] = v
                if fill(pos + 1): return True
                g[r, c] = -1
        return False
    fill(0)
    return g.flatten()


def gen_sudoku_sets(ypool, n_sets, seed):
    """Balanced valid/invalid 4x4 grids; y=0 are hard negatives (valid grid with two cells swapped)."""
    rng = random.Random(seed)
    by_digit = [(ypool == d).nonzero().flatten() for d in range(V)]
    idx = torch.zeros(n_sets, N, dtype=torch.long); lab = torch.zeros(n_sets, dtype=torch.long)
    for j in range(n_sets):
        grid = gen_valid_grid(rng)
        if rng.random() < 0.5:
            lab[j] = 1
        else:                                            # perturb to a hard negative
            for _ in range(20):
                a, b = rng.sample(range(N), 2)
                if grid[a] != grid[b]:
                    g2 = grid.copy(); g2[a], g2[b] = g2[b], g2[a]
                    if not sudoku_valid(torch.tensor(g2)[None]).item():
                        grid = g2; break
            lab[j] = 0
        for c in range(N):
            pool = by_digit[grid[c]]; idx[j, c] = pool[rng.randrange(len(pool))]
    return idx, lab


@torch.no_grad()
def eval_acc(model, imgs, idx, lab, bs=512):
    model.eval(); correct = 0
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        p = probs(model, imgs[b].to(DEV))                            # [B,16,1,28,28]->[B,16,V]
        pred = sudoku_valid(p.argmax(-1)).long().cpu()
        correct += (pred == lab[i:i + bs]).sum().item()
    model.train(); return correct / len(idx)


@torch.no_grad()
def predict(model, imgs, idx, bs=512):                  # per-instance concept probs + pred label
    model.eval(); ps, pl = [], []
    for i in range(0, len(idx), bs):
        p = probs(model, imgs[idx[i:i + bs]].to(DEV))
        ps.append(p.cpu()); pl.append(sudoku_valid(p.argmax(-1)).long().cpu())
    model.train(); return torch.cat(ps), torch.cat(pl)


# Appendix C, Sudoku. Algorithm 1 uses digit permutations, which preserve the validity reward.
def run(method, K, M, epochs, seed, lr, bs, loss_type, imgs_tr, ytr, imgs_te, logf,
        n_sets, imgs_val, yval):
    set_seed(seed)
    tr_idx, tr_lab = gen_sudoku_sets(ytr, n_sets, seed)
    va_idx, va_lab = gen_sudoku_sets(yval, 4000, seed + 777)
    te_idx, te_lab = gen_sudoku_sets(imgs_te[1], 4000, 424242)                # imgs_te=(x,y)
    xte, yte_pool = imgs_te[0], imgs_te[1]                                    # yte_pool: digit labels of test images
    model = CNN(V=V).to(DEV); opt = torch.optim.Adam(model.parameters(), lr=lr)
    open(logf, "w").close()
    best_val = -1.0                                                          # for dumping preds at best-val epoch
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n_sets)
        for i in range(0, n_sets, bs):
            b = tr_idx[perm[i:i + bs]]; yb = tr_lab[perm[i:i + bs]].to(DEV)
            p = probs(model, imgs_tr[b].to(DEV))
            loss = indecater_loss(p, yb, K, sudoku_valid, loss_type) if method == "indecater" \
                else rloo_loss(p, yb, K, M if method == "orbit" else 0, sudoku_valid, loss_type)
            opt.zero_grad(); loss.backward(); opt.step()
        va = eval_acc(model, imgs_val, va_idx, va_lab)
        te = eval_acc(model, xte, te_idx, te_lab)
        if va > best_val:                                                   # best-val epoch: dump raw test preds
            best_val = va
            cp, pl = predict(model, xte, te_idx)
            np.savez_compressed(logf[:-4] + "_preds.npz", concept_probs=cp.half().numpy(),
                                pred_label=pl.numpy(), true_label=te_lab.numpy(),
                                true_concepts=yte_pool[te_idx].numpy(), epoch=ep)
        with open(logf, "a") as f:
            f.write(f"epoch {ep}\tloss {float(loss):.4f}\tval_acc {va:.4f}\ttest_acc {te:.4f}\n")
    # test at best-val epoch
    import re
    rows = [(float(re.search(r'val_acc ([0-9.]+)', l).group(1)),
             float(re.search(r'test_acc ([0-9.]+)', l).group(1))) for l in open(logf)]
    return rows[int(np.argmax([r[0] for r in rows]))][1]


def main():
    from run_record import record
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="orbit", choices=["rloo", "indecater", "orbit"])
    ap.add_argument("--K", type=int, default=8); ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--loss", default="nll", choices=["nll", "linear"])
    ap.add_argument("--n_sets", type=int, default=8000); ap.add_argument("--outdir", default="runs_sudoku")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    xtr, ytr = load(True); xte, yte = load(False)
    xval, yval = xtr[50000:], ytr[50000:]; xtr, ytr = xtr[:50000], ytr[:50000]
    print(f"SUDOKU4 method={args.method} K={args.K} loss={args.loss} device={DEV}")
    accs = []
    for s in range(args.seeds):
        logf = os.path.join(args.outdir, f"{args.method}_K{args.K}_{args.loss}_seed{s}.log")
        record(args, logf, args.method, s, "best validation accuracy")
        acc = run(args.method, args.K, args.M, args.epochs, s, args.lr, args.bs, args.loss,
                  xtr, ytr, (xte, yte), logf, args.n_sets, xval, yval)
        accs.append(acc); print(f"  seed{s} test@bestval {acc:.3f}", flush=True)
    print(f"== {args.method} K={args.K} loss={args.loss}: test {np.mean(accs):.3f}+-{np.std(accs):.3f} ==")


if __name__ == "__main__":
    main()
