"""
RSBench Kandinsky, real-perception test of the small-K reliability claim (branch orbit-vs-indecater-scale).

Task (grounded from rssgen; phi verified 500/500 against the dataset labels): input is a 120x360 image =
3 figures x 3 colored shapes. Concepts = 18 categoricals (per figure [s1,c1,s2,c2,s3,c3]; shape and color
each in 3 values). Per-figure pattern = some pair matches in BOTH color and shape while the third differs
in shape; label = pattern holds in ALL 3 figures. Reward symmetry G = S_3(colors) x S_3(shapes), |G|=36.

Compares vanilla RLOO / IndeCateR / orbit (averaged over G) at a chosen sample budget K, with --loss
{nll,linear}. Perception is a real scene CNN, so this tests whether orbit's small-K edge survives on a
real benchmark. Per-epoch held-out eval; best-over-training reported.
"""
import argparse, glob, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import joblib

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DATA = os.path.expanduser(os.environ.get("KANDINSKY_ROOT", "~/.cache/orbita/kand_data"))
# concept layout: 18 flat = 3 figures x [s,c,s,c,s,c]. shape slots / color slots (flat indices):
SHP = [0, 2, 4, 6, 8, 10, 12, 14, 16]
COL = [1, 3, 5, 7, 9, 11, 13, 15, 17]


def remap(v):                                            # shapes {4,5,6}->{0,1,2}; colors {1,2,3}->{0,1,2}
    return v - 4 if v >= 4 else v - 1


def load_split(split, limit=None):
    fs = sorted(glob.glob(f"{DATA}/{split}/*.joblib"), key=lambda p: int(os.path.basename(p)[:-7]))
    if not fs:
        raise FileNotFoundError(f"Set KANDINSKY_ROOT to the RSBench directory containing {split}/*.joblib")
    if limit: fs = fs[:limit]
    imgs, cons, labs = [], [], []
    for f in fs:
        d = joblib.load(f)
        im = Image.open(f.replace(".joblib", ".png")).convert("RGB")          # 360x120 -> (H120,W360)
        imgs.append(torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255.0)
        con = [remap(v) for fig in d["meta"]["concepts"] for v in fig]         # 18 flat, indices 0-2
        cons.append(torch.tensor(con, dtype=torch.long)); labs.append(int(d["label"]))
    return torch.stack(imgs), torch.stack(cons), torch.tensor(labs, dtype=torch.long)


def kand_reward(w):                                      # w[...,18] indices -> bool[...] (the verified phi)
    fig = w.reshape(*w.shape[:-1], 3, 6)
    s1, c1, s2, c2, s3, c3 = (fig[..., k] for k in range(6))
    A = (c1 == c2) & (s1 == s2) & (s1 != s3)
    B = (c1 == c3) & (s1 == s3) & (s1 != s2)
    C = (c2 == c3) & (s2 == s3) & (s1 != s3)
    return (A | B | C).all(-1)


class KandCNN(nn.Module):
    def __init__(self, ncon=18, V=3):
        super().__init__()
        self.ncon, self.V = ncon, V
        c = [3, 16, 32, 64, 128, 256]
        self.conv = nn.ModuleList([nn.Conv2d(c[i], c[i + 1], 3, padding=1) for i in range(5)])
        self.head = nn.Linear(256 * 3 * 11, ncon * V)                         # 120,360 -> /2^5 = 3,11

    def forward(self, x):                                # x[B,3,120,360] -> p[B,18,3]
        for cv in self.conv:
            x = F.max_pool2d(F.relu(cv(x)), 2)
        return F.softmax(self.head(x.flatten(1)).reshape(-1, self.ncon, self.V), -1)


def sample_worlds(p, K):                                 # p[B,18,3] -> w[B,K,18]
    return torch.distributions.Categorical(probs=p).sample((K,)).permute(1, 0, 2).contiguous()


def logq(p, w):                                          # p[B,18,3], w[B,K,18] -> [B,K]
    B, K, n = w.shape
    pe = p.unsqueeze(1).expand(B, K, n, p.shape[-1])
    return torch.log(pe.gather(3, w.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)).sum(-1)


# Algorithm 1 uses independent permutations of shapes and colors for Kandinsky.
def orbit_score(p, w, M):                                # Rao-Blackwell score over G=S_3xS_3, [B,K]
    dev = w.device
    # Appendix C, Kandinsky. Algorithm 1, lines 3 and 8 act separately on shapes and colors.
    sp = torch.stack([torch.randperm(3, device=dev) for _ in range(M)])       # shape perms [M,3]
    cp = torch.stack([torch.randperm(3, device=dev) for _ in range(M)])       # color perms [M,3]
    sp[0] = torch.arange(3, device=dev); cp[0] = torch.arange(3, device=dev)  # anchor identity
    wr = w.unsqueeze(2).repeat(1, 1, M, 1)                                     # [B,K,M,18]
    wr[..., SHP] = sp[:, w[..., SHP]].permute(1, 2, 0, 3)                      # relabel shapes
    wr[..., COL] = cp[:, w[..., COL]].permute(1, 2, 0, 3)                      # relabel colors
    B, K, _, n = wr.shape
    pe = p.view(B, 1, 1, n, 3).expand(B, K, M, n, 3)
    # Lines 9-12. Score all 18 slots jointly before normalizing across the M relabelings.
    logq_r = torch.log(pe.gather(4, wr.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)).sum(-1)   # [B,K,M]
    wts = torch.softmax(logq_r.detach(), dim=-1)
    return (wts * logq_r).sum(-1)


def rloo_loss(p, y, K, M, loss_type):
    w = sample_worlds(p, K)
    # Lines 5-6. Evaluate the scene rule only on original samples.
    f = (kand_reward(w).long() == y[:, None]).float()
    f_mean = f.mean(1)
    score = orbit_score(p, w, M) if M > 0 else logq(p, w)
    if loss_type == "linear":
        b = (f.sum(1, keepdim=True) - f) / (K - 1); adv = (f - b).detach()
        return -(adv * score).mean()
    # Lines 14-18. Center the rewards and use the NLL surrogate from Appendix F.
    rloo = (score * (f - f_mean.unsqueeze(1)).detach()).sum(1) / (K - 1)
    prob = (f_mean - rloo).detach() + rloo
    return -(prob.clamp_min(1e-8)).log().mean()


def indecater_loss(p, y, K, loss_type):                  # exact per-concept sum over its 3 values
    B, n, V = p.shape
    w = sample_worlds(p, K); dev = w.device
    icr = p.new_zeros(B)
    for i in range(n):
        wi = w.unsqueeze(2).repeat(1, 1, V, 1)
        wi[:, :, :, i] = torch.arange(V, device=dev).view(1, 1, V)
        r = (kand_reward(wi).long() == y[:, None, None]).float()              # [B,K,V]
        icr = icr + (r.mean(1).detach() * p[:, i, :]).sum(1)
    return -icr.mean() if loss_type == "linear" else -(icr.clamp_min(1e-8)).log().mean()


@torch.no_grad()
def eval_acc(model, imgs, labs, bs=256):
    model.eval(); correct = 0
    for i in range(0, len(imgs), bs):
        p = model(imgs[i:i + bs].to(DEV))
        pred = kand_reward(p.argmax(-1)).long().cpu()                          # MAP-world prediction
        correct += (pred == labs[i:i + bs]).sum().item()
    model.train(); return correct / len(imgs)


@torch.no_grad()
def predict(model, imgs, bs=256):                        # per-instance concept probs + pred label
    model.eval(); ps, pl = [], []
    for i in range(0, len(imgs), bs):
        p = model(imgs[i:i + bs].to(DEV))
        ps.append(p.cpu()); pl.append(kand_reward(p.argmax(-1)).long().cpu())
    model.train(); return torch.cat(ps), torch.cat(pl)


def run(method, K, M, epochs, seed, lr, bs, loss_type, xtr, ytr, xte, yte, cte, logf):
    torch.manual_seed(seed); np.random.seed(seed)
    model = KandCNN().to(DEV); opt = torch.optim.Adam(model.parameters(), lr=lr)
    open(logf, "w").close(); best = 0.0
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), bs):
            b = perm[i:i + bs]; p = model(xtr[b].to(DEV)); yb = ytr[b].to(DEV)
            loss = indecater_loss(p, yb, K, loss_type) if method == "indecater" \
                else rloo_loss(p, yb, K, M if method == "orbit" else 0, loss_type)
            opt.zero_grad(); loss.backward(); opt.step()
        acc = eval_acc(model, xte, yte)
        if acc > best:                                   # best eval epoch: dump raw test preds
            best = acc
            torch.save(model.state_dict(), logf[:-4] + "_best.pt")
            cp, pl = predict(model, xte)
            np.savez_compressed(logf[:-4] + "_preds.npz", concept_probs=cp.half().numpy(),
                                pred_label=pl.numpy(), true_label=yte.numpy(),
                                true_concepts=cte.numpy(), epoch=ep)
        with open(logf, "a") as f: f.write(f"epoch {ep}\tloss {float(loss):.4f}\teval_acc {acc:.4f}\n")
    return best


def main():
    from run_record import record
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="orbit", choices=["rloo", "indecater", "orbit"])
    ap.add_argument("--K", type=int, default=8); ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--loss", default="nll", choices=["nll", "linear"])
    ap.add_argument("--ntrain", type=int, default=5000); ap.add_argument("--outdir", default="runs_kand")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    xtr, _, ytr = load_split("train", args.ntrain); xte, cte, yte = load_split("test")
    print(f"KAND method={args.method} K={args.K} loss={args.loss} train={len(xtr)} test={len(xte)} "
          f"posrate={float(ytr.float().mean()):.2f} device={DEV}")
    accs = []
    for s in range(args.seeds):
        logf = os.path.join(args.outdir, f"{args.method}_K{args.K}_{args.loss}_seed{s}.log")
        record(args, logf, args.method, s, "best test accuracy (legacy control)")
        acc = run(args.method, args.K, args.M, args.epochs, s, args.lr, args.bs, args.loss,
                  xtr, ytr, xte, yte, cte, logf)
        accs.append(acc); print(f"  seed{s} best_acc {acc:.3f}", flush=True)
    print(f"== {args.method} K={args.K} loss={args.loss}: best_acc {np.mean(accs):.3f}+-{np.std(accs):.3f} ==")


if __name__ == "__main__":
    main()
