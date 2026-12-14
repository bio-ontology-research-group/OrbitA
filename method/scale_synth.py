"""
Large-V scale experiment for the reframe (branch orbit-vs-indecater-scale).

Question: as the concept space V grows, does orbit-averaging keep IndeCateR-level ACCURACY at a
fraction of the reward-evaluation COST? Theory says yes: orbit is K reward-evals/step (the reward is
G-invariant, constant on the orbit) while IndeCateR is n*V*K. MNIST caps V at 10, so we use a synthetic
perception (a small MLP over noisy per-value embeddings) to make V a free knob. Reward = has-a-repeat
(S_V-invariant). Reuses the grounded NLL estimators from groupavg_rloo.

Metrics per (method, V): best held-out label accuracy (argmax-world prediction, no 2^V DP) and the
median per-step loss+backward time (captures the n*V vs K*M reward-eval cost). Writes a per-epoch log.

Run: uv run python scale_synth.py --V 20 --method orbit --n 4 --epochs 20 --seeds 3
"""
import argparse, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from groupavg_rloo import rloo_loss, indecater_loss, has_rep, set_seed, DEV


def make_data(V, n, n_sets, seed, dim, noise, E):
    """Balanced has-a-repeat sets of synthetic items; feats [n_sets,n,dim], labels [n_sets]."""
    g = torch.Generator().manual_seed(seed)
    vals = torch.zeros(n_sets, n, dtype=torch.long)
    lab = torch.zeros(n_sets, dtype=torch.long)
    for j in range(n_sets):
        if torch.rand(1, generator=g).item() < 0.5:                      # all-distinct -> label 0
            v = torch.randperm(V, generator=g)[:n]
        else:                                                            # forced repeat -> label 1
            d = torch.randint(V, (1,), generator=g).item()
            rest = torch.randint(V, (n - 2,), generator=g)
            v = torch.cat([torch.tensor([d, d]), rest])[torch.randperm(n, generator=g)]
        vals[j] = v
        lab[j] = int(has_rep(v.unsqueeze(0)).item())
    feats = E[vals] + noise * torch.randn(n_sets, n, dim, generator=g)
    return feats, lab, vals                                               # vals = ground-truth concepts


class Perc(nn.Module):
    def __init__(self, dim, V, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, V))

    def forward(self, x):                                                # x [B,n,dim] -> p [B,n,V]
        B, n, d = x.shape
        return F.softmax(self.net(x.reshape(B * n, d)).reshape(B, n, -1), -1)


@torch.no_grad()
def eval_acc(model, feats, lab, bs=1024):
    model.eval(); correct = 0
    for i in range(0, len(feats), bs):
        p = model(feats[i:i + bs].to(DEV))
        pred = has_rep(p.argmax(-1)).long().cpu()                        # MAP-world prediction (no 2^V DP)
        correct += (pred == lab[i:i + bs]).sum().item()
    model.train(); return correct / len(feats)


@torch.no_grad()
def predict(model, feats, bs=1024):                                      # per-instance concept probs + pred label
    model.eval(); ps, pl = [], []
    for i in range(0, len(feats), bs):
        p = model(feats[i:i + bs].to(DEV))
        ps.append(p.cpu()); pl.append(has_rep(p.argmax(-1)).long().cpu())
    model.train(); return torch.cat(ps), torch.cat(pl)


def loss_for(method, p, yb, K, M, loss_type="nll"):
    if method == "indecater":
        return indecater_loss(p, yb, K, has_rep, loss_type)
    # Appendix C, synthetic control. Keep Algorithm 1 and the repeat predicate while changing perception.
    return rloo_loss(p, yb, K, M if method == "orbit" else 0, has_rep, loss_type)


def run(method, V, n, dim, noise, K, M, epochs, seed, n_sets, bs, lr, logdir, loss_type="nll"):
    set_seed(seed)
    g = torch.Generator().manual_seed(1234)
    E = torch.randn(V, dim, generator=g)                                 # fixed per-value embedding
    xtr, ytr, _ = make_data(V, n, n_sets, seed, dim, noise, E)
    xte, yte, vte = make_data(V, n, 4000, 9999, dim, noise, E)            # vte = ground-truth test concepts
    model = Perc(dim, V).to(DEV); opt = torch.optim.Adam(model.parameters(), lr=lr)
    logf = os.path.join(logdir, f"{method}_V{V}_K{K}_M{M}_seed{seed}.log"); open(logf, "w").close()
    step_times, best = [], 0.0
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n_sets)
        for i in range(0, n_sets, bs):
            b = perm[i:i + bs]; p = model(xtr[b].to(DEV)); yb = ytr[b].to(DEV)
            torch.cuda.synchronize() if DEV == "cuda" else None; t0 = time.time()
            loss = loss_for(method, p, yb, K, M, loss_type)
            opt.zero_grad(); loss.backward(); opt.step()
            torch.cuda.synchronize() if DEV == "cuda" else None; step_times.append(time.time() - t0)
        acc = eval_acc(model, xte, yte)
        if acc > best:                                                   # best eval epoch: dump raw test preds
            best = acc
            torch.save(model.state_dict(), logf[:-4] + "_best.pt")
            cp, pl = predict(model, xte)
            np.savez_compressed(logf[:-4] + "_preds.npz", concept_probs=cp.half().numpy(),
                                pred_label=pl.numpy(), true_label=yte.numpy(),
                                true_concepts=vte.numpy(), epoch=ep)
        with open(logf, "a") as f:
            f.write(f"epoch {ep}\tloss {float(loss):.4f}\teval_acc {acc:.4f}\tstep_ms {np.median(step_times)*1e3:.1f}\n")
    return best, float(np.median(step_times) * 1e3)                      # best acc, median step ms


def main():
    from run_record import record
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="orbit", choices=["rloo", "indecater", "orbit"])
    ap.add_argument("--V", type=int, default=20); ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--dim", type=int, default=32); ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--K", type=int, default=64); ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n_sets", type=int, default=20000); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--outdir", default="runs_scale")
    ap.add_argument("--seed", type=int, default=-1, help="run a single seed (for Slurm arrays); -1 = loop --seeds")
    ap.add_argument("--loss", default="nll", choices=["nll","linear"])
    args = ap.parse_args()
    logdir = os.path.join(args.outdir, f"n{args.n}_dim{args.dim}_noise{args.noise:g}" + ("" if args.loss=="nll" else "_"+args.loss))
    os.makedirs(logdir, exist_ok=True)
    print(f"SCALE method={args.method} V={args.V} n={args.n} dim={args.dim} device={DEV}")
    accs, times = [], []
    seeds = [args.seed] if args.seed >= 0 else list(range(args.seeds))
    for s in seeds:
        path = os.path.join(logdir, f"{args.method}_V{args.V}_K{args.K}_M{args.M}_seed{s}.log")
        record(args, path, args.method, s, "best test accuracy (legacy control)")
        acc, ms = run(args.method, args.V, args.n, args.dim, args.noise, args.K, args.M,
                      args.epochs, s, args.n_sets, args.bs, args.lr, logdir, args.loss)
        accs.append(acc); times.append(ms); print(f"  seed{s} best_acc {acc:.3f} step_ms {ms:.1f}", flush=True)
    print(f"== {args.method} V={args.V}: best_acc {np.mean(accs):.3f}+-{np.std(accs):.3f}  step_ms {np.median(times):.1f} ==")


if __name__ == "__main__":
    main()
