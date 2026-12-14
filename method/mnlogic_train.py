"""
MNISTLogic (RSBench MNLogic) trainer — STEP 1: shared loader + VANILLA RLOO smoke test.

Task: n MNIST tiles, each a handwritten 0/1 = a concept bit; label y = logic(bits). Only y is
supervised. This is the external-validity home for the orbit-averaging story (collapse-rate vs |G|,
where |G| = # reasoning-shortcut solutions from RSBench countrss). Here we FIRST confirm the data
pipeline trains under vanilla RLOO on a LOW-symmetry rung (default Or(And(a,b),Not(c)), |G|=2), where
vanilla should learn. Orbit-averaging over the formula's RS group (from countrss) is added next.

Reuses perception/sampling/RLOO helpers from groupavg_rloo.py; only the DATA loader and the REWARD
(logic formula instead of has-a-repeat) are new.

Data (from rssgen): <data_dir>/{train,val,test,ood}/{i}.png (RGBA 28x(28*n) grayscale strip of tiles)
                    + {i}.joblib = {"label": bool, "meta": {"concepts": [bool,...]}}.

Hygiene: per-epoch training log + per-instance preds saved under runs_mnlogic/<tag>/.
Run: uv run python method/mnlogic_train.py --data_dir <dir> --formula or_and_notc --epochs 6
"""
import argparse, glob, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
import joblib
from PIL import Image

from groupavg_rloo import (CNN, sample_worlds, world_logq, world_logq_multi, set_seed, ece, DEV)

# --- logic formulas over n bits (w[...,n] int {0,1}) -> label {0,1}. Must MATCH rssgen's formula. ---
def _b(w, i): return (w[..., i] == 1)
FORMULAS = {
    # rung 1 (|G|=2): Or(And(a,b), Not(c))
    "or_and_notc": lambda w: ((_b(w, 0) & _b(w, 1)) | (~_b(w, 2))).long(),
    # rung 2 (|G|=6): And(a,b,c)
    "and3":        lambda w: (_b(w, 0) & _b(w, 1) & _b(w, 2)).long(),
    # rung 3 (|G|=8): And(a,b)  (c free)
    "and2":        lambda w: (_b(w, 0) & _b(w, 1)).long(),
    # rung 4 (|G|=24): Xor(a, Xor(b,c)) = parity
    "xor3":        lambda w: ((w[..., 0] ^ w[..., 1] ^ w[..., 2]) == 1).long(),
}


class MNLogicSplit:
    """Loads one split (train/val/test/ood) fully into tensors."""
    def __init__(self, data_dir, split, n_digits, formula_fn, verify=True):
        d = os.path.join(data_dir, split)
        ids = sorted(int(os.path.splitext(os.path.basename(p))[0]) for p in glob.glob(os.path.join(d, "*.joblib")))
        imgs, concepts, labels = [], [], []
        for i in ids:
            im = Image.open(os.path.join(d, f"{i}.png")).convert("L")   # grayscale strip
            a = np.asarray(im, dtype=np.float32) / 255.0                 # [28, 28*n]
            H, W = a.shape
            assert H == 28 and W == 28 * n_digits, f"unexpected image {a.shape} for n={n_digits}"
            tiles = np.stack([a[:, k * 28:(k + 1) * 28] for k in range(n_digits)])  # [n,28,28]
            rec = joblib.load(os.path.join(d, f"{i}.joblib"))
            c = np.asarray(rec["meta"]["concepts"], dtype=np.int64)      # [n] bits
            imgs.append(tiles); concepts.append(c); labels.append(int(bool(rec["label"])))
        self.x = torch.tensor(np.stack(imgs)).unsqueeze(2)               # [N,n,1,28,28]
        # MNIST normalization
        self.x = (self.x - 0.1307) / 0.3081
        self.c = torch.tensor(np.stack(concepts))                       # [N,n]
        self.y = torch.tensor(labels).long()                           # [N]
        self.n = n_digits
        if verify:  # correctness: our formula on TRUE concepts must reproduce the stored label
            pred = formula_fn(self.c)
            mism = int((pred != self.y).sum())
            assert mism == 0, f"formula '{split}' mismatches stored label on {mism}/{len(self.y)}"


def probs(model, imgs):                                    # imgs[B,n,1,28,28] -> [B,n,V]
    B, n = imgs.shape[:2]
    return F.softmax(model(imgs.reshape(B * n, 1, 28, 28)), 1).reshape(B, n, -1)


def flip_group(formula_fn, n):
    """The label-preserving per-digit bit-relabeling group = {mask in {0,1}^n : f(w^mask)=f(w) for all
    w}. Bit-flip masks form a group (closed under XOR); averaging the RLOO score over w->w^mask for
    mask in this group is a valid Rao-Blackwellization over (a subgroup of) the reward symmetry.
    Distinct from countrss |G| (the x-axis / task ambiguity); this is the group we average over."""
    worlds = torch.tensor([[int(b) for b in f"{v:0{n}b}"] for v in range(2 ** n)])  # [2^n, n]
    fw = formula_fn(worlds)                                                          # [2^n]
    masks = []
    for mv in range(2 ** n):
        mask = torch.tensor([int(b) for b in f"{mv:0{n}b}"])
        if torch.equal(formula_fn(worlds ^ mask), fw):     # preserves label on ALL worlds
            masks.append(mask)
    return torch.stack(masks)                              # [Gflip, n], includes identity (mask 0)


def rloo_loss(p, y, formula_fn, K, orbit_masks=None):
    w = sample_worlds(p, K)                                # [B,K,n] bits in {0,1}
    r = (formula_fn(w) == y[:, None]).float()              # reward: sampled label == true label
    b = (r.sum(1, keepdim=True) - r) / (K - 1)
    adv = (r - b).detach()
    if orbit_masks is None:                                # vanilla RLOO
        score = world_logq(p, w)                           # [B,K]
    else:                                                  # orbit-averaged over the flip group
        # Section 5, flip symmetry. Algorithm 1, lines 8-12 use XOR here with the supplied masks.
        M = orbit_masks.shape[0]
        wr = (w.unsqueeze(2) ^ orbit_masks.view(1, 1, M, -1)).contiguous()  # [B,K,M,n]
        logq_r = world_logq_multi(p, wr)                   # [B,K,M]
        wts = torch.softmax(logq_r.detach(), dim=-1)       # q-weighted orbit posterior
        score = (wts * logq_r).sum(-1)                     # [B,K] Rao-Blackwell score
    # Linear RLOO variant of line 14, without the NLL transformation of lines 15-16.
    return -(adv * score).mean()


# ---- gradient-direction diagnostic: is vanilla parity's gradient misdirected like has-a-repeat's? ----
def exact_correct_prob(p, y, formula_fn, n):
    """P(phi(w)==y) exactly, by enumerating all 2^n worlds (n small). Differentiable in p. p:[B,n,V]."""
    B, dev = p.shape[0], p.device
    worlds = torch.tensor([[int(b) for b in f"{v:0{n}b}"] for v in range(2 ** n)], device=dev)  # [W,n]
    fw = formula_fn(worlds)                                # [W] in {0,1}
    Wn = worlds.shape[0]
    idx = worlds.view(1, Wn, n, 1).expand(B, Wn, n, 1)     # [B,W,n,1]
    pw = p.unsqueeze(1).expand(B, Wn, n, p.shape[-1]).gather(3, idx).squeeze(-1).prod(-1)  # [B,W] P(world)
    match = (fw.view(1, Wn) == y.view(B, 1)).float()       # [B,W]
    return (pw * match).sum(-1).clamp_min(1e-12)           # [B]


def _flatgrad(model):
    return torch.cat([g.grad.flatten() for g in model.parameters() if g.grad is not None])


def grad_diag(model, imgs, y, formula_fn, orbit_masks, K, T=12):
    """Return (grad_std, cos_to_exact): does the sampled RLOO gradient point along the EXACT gradient?
    cos near 1 = aligned (no direction problem); cos near 0 = misdirected (the has-a-repeat disease)."""
    n = imgs.shape[1]
    model.zero_grad(set_to_none=True)
    p = probs(model, imgs)
    (-exact_correct_prob(p, y, formula_fn, n).log().mean()).backward()   # exact -log P(correct)
    gex = _flatgrad(model); gexn = gex / gex.norm().clamp_min(1e-12)
    draws = []
    for _ in range(T):
        model.zero_grad(set_to_none=True)
        rloo_loss(probs(model, imgs), y, formula_fn, K, orbit_masks).backward()
        draws.append(_flatgrad(model))
    model.zero_grad(set_to_none=True)
    D = torch.stack(draws); mg = D.mean(0)
    return float(D.std(0).mean()), float(torch.dot(mg / mg.norm().clamp_min(1e-12), gexn))


@torch.no_grad()
def evaluate(model, split, formula_fn, orbit_masks):
    x = split.x.to(DEV); p = probs(model, x)               # [N,n,V]
    pred_bits = p.argmax(-1).cpu()                         # [N,n]
    true = split.c                                         # [N,n]
    concept_acc = float((pred_bits == true).float().mean())
    # concept-acc UP TO the flip group (best label-preserving relabeling): the identifiable quality
    cg = max(float(((pred_bits ^ m) == true).float().mean()) for m in orbit_masks)
    # label accuracy: MAP bits -> formula -> compare to true label (the IDENTIFIABLE escape target)
    label_pred = formula_fn(pred_bits)
    label_acc = float((label_pred == split.y).float().mean())
    return dict(concept_acc=concept_acc, concept_acc_modG=cg, label_acc=label_acc), pred_bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--formula", default="or_and_notc", choices=list(FORMULAS))
    ap.add_argument("--n_digits", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--outdir", default="runs_mnlogic")
    ap.add_argument("--orbit", action="store_true", help="orbit-average the score over the flip group")
    ap.add_argument("--beta", type=float, default=0.0, help="entropy bonus weight (anti-collapse stabilizer)")
    args = ap.parse_args()
    fn = FORMULAS[args.formula]
    set_seed(args.seed)
    all_masks = flip_group(fn, args.n_digits)              # label-preserving flip group (incl. identity)
    orbit_masks = all_masks.to(DEV) if args.orbit else None

    tr = MNLogicSplit(args.data_dir, "train", args.n_digits, fn)
    te = MNLogicSplit(args.data_dir, "test", args.n_digits, fn)
    print(f"loaded train={len(tr.y)} test={len(te.y)} formula={args.formula} "
          f"flip_group={all_masks.shape[0]} orbit={args.orbit} beta={args.beta} "
          f"label_balance_tr={float(tr.y.float().mean()):.2f} device={DEV}")

    tag = f"{args.formula}_{'orbit' if args.orbit else 'vanilla'}_b{args.beta:g}_s{args.seed}"
    outdir = os.path.join(args.outdir, tag); os.makedirs(outdir, exist_ok=True)
    logf = os.path.join(outdir, "train.log")
    with open(logf, "w") as f:
        f.write("epoch\ttrain_loss\ttest_label_acc\ttest_concept_acc\ttest_concept_acc_modG\t"
                "grad_std\tcos_to_exact\ttime_s\n")

    model = CNN(2).to(DEV)                                  # 2 classes: bit 0/1
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    N = len(tr.y)
    fbx = tr.x[:args.bs].to(DEV); fby = tr.y[:args.bs].to(DEV)   # fixed batch for the grad diagnostic
    for ep in range(args.epochs):
        model.train(); perm = torch.randperm(N); t0 = time.time(); tot = 0.0; nb = 0
        for i in range(0, N, args.bs):
            b = perm[i:i + args.bs]; imgs = tr.x[b].to(DEV); yb = tr.y[b].to(DEV)
            p = probs(model, imgs)
            loss = rloo_loss(p, yb, fn, args.K, orbit_masks)
            if args.beta > 0:                              # entropy bonus: fight policy collapse
                H = -(p.clamp_min(1e-9).log() * p).sum(-1).mean()
                loss = loss - args.beta * H
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss); nb += 1
        gstd, cos = grad_diag(model, fbx, fby, fn, orbit_masks, args.K)   # direction diagnostic
        model.eval()
        m, _ = evaluate(model, te, fn, all_masks)
        with open(logf, "a") as f:
            f.write(f"{ep}\t{tot/nb:.5f}\t{m['label_acc']:.4f}\t{m['concept_acc']:.4f}\t"
                    f"{m['concept_acc_modG']:.4f}\t{gstd:.4e}\t{cos:.4f}\t{time.time()-t0:.1f}\n")
        print(f"ep{ep} loss {tot/nb:.4f} label_acc {m['label_acc']:.3f} cos_to_exact {cos:.3f} "
              f"c_modG {m['concept_acc_modG']:.3f} ({time.time()-t0:.0f}s)")

    model.eval(); m, pred = evaluate(model, te, fn, all_masks)
    with open(logf, "a") as f:
        f.write(f"# TEST\tlabel_acc {m['label_acc']:.4f}\tconcept_acc {m['concept_acc']:.4f}\t"
                f"concept_acc_modG {m['concept_acc_modG']:.4f}\n")
    np.savez_compressed(os.path.join(outdir, "preds.npz"),
                        pred_bits=pred.numpy(), true_bits=te.c.numpy(), label=te.y.numpy())
    print(f"TEST {args.formula} {'orbit' if args.orbit else 'vanilla'}: label_acc {m['label_acc']:.3f} "
          f"concept_acc_modG {m['concept_acc_modG']:.3f} | saved under {outdir}")


if __name__ == "__main__":
    main()
