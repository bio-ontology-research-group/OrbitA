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


def rloo_loss(p, y, formula_fn, K, M=0):
    w = sample_worlds(p, K)                                # [B,K,n] bits in {0,..,V-1}
    r = (formula_fn(w) == y[:, None]).float()              # reward: sampled label == true label
    b = (r.sum(1, keepdim=True) - r) / (K - 1)
    adv = (r - b).detach()
    score = world_logq(p, w)                               # [B,K]  (M>0 orbit added in step 2)
    return -(adv * score).mean()


@torch.no_grad()
def evaluate(model, split):
    x = split.x.to(DEV); p = probs(model, x)               # [N,n,V]
    pred_bits = p.argmax(-1)                                # [N,n]
    concept_acc = float((pred_bits.cpu() == split.c).float().mean())
    return concept_acc, pred_bits.cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--formula", default="or_and_notc", choices=list(FORMULAS))
    ap.add_argument("--n_digits", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--outdir", default="runs_mnlogic")
    args = ap.parse_args()
    fn = FORMULAS[args.formula]
    set_seed(args.seed)

    tr = MNLogicSplit(args.data_dir, "train", args.n_digits, fn)
    te = MNLogicSplit(args.data_dir, "test", args.n_digits, fn)
    print(f"loaded train={len(tr.y)} test={len(te.y)} formula={args.formula} "
          f"label_balance_tr={float(tr.y.float().mean()):.2f} device={DEV}")

    tag = f"{args.formula}_seed{args.seed}"
    outdir = os.path.join(args.outdir, tag); os.makedirs(outdir, exist_ok=True)
    logf = os.path.join(outdir, "train.log")
    with open(logf, "w") as f:
        f.write("epoch\ttrain_loss\ttrain_concept_acc\ttest_concept_acc\ttime_s\n")

    model = CNN(2).to(DEV)                                  # 2 classes: bit 0/1
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    N = len(tr.y)
    for ep in range(args.epochs):
        model.train(); perm = torch.randperm(N); t0 = time.time(); tot = 0.0; nb = 0
        for i in range(0, N, args.bs):
            b = perm[i:i + args.bs]; imgs = tr.x[b].to(DEV); yb = tr.y[b].to(DEV)
            p = probs(model, imgs)
            loss = rloo_loss(p, yb, fn, args.K)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss); nb += 1
        model.eval()
        tr_ca, _ = evaluate(model, tr); te_ca, _ = evaluate(model, te)
        with open(logf, "a") as f:
            f.write(f"{ep}\t{tot/nb:.5f}\t{tr_ca:.4f}\t{te_ca:.4f}\t{time.time()-t0:.1f}\n")
        print(f"ep{ep} loss {tot/nb:.4f} train_concept_acc {tr_ca:.3f} test_concept_acc {te_ca:.3f} "
              f"({time.time()-t0:.0f}s)")

    model.eval(); _, pred = evaluate(model, te)
    np.savez_compressed(os.path.join(outdir, "preds.npz"),
                        pred_bits=pred.numpy(), true_bits=te.c.numpy(), label=te.y.numpy())
    print(f"saved preds+log under {outdir}")


if __name__ == "__main__":
    main()
