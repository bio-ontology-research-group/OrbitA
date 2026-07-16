"""
Calibration (ECE) from saved *_preds.npz.

(a) CONCEPT ECE up-to-relabeling  -- cheap for ANY task with saved concept_probs + true_concepts.
    Confidence = max_v concept_probs (per cell); correctness = (best-global-relabel(argmax) == true).
    The relabeling is the same Hungarian assignment concept_acc.py uses (labels are only identifiable
    up to a global value-permutation), applied before scoring correctness. 15-bin ECE over all cells.

(b) LABEL ECE  -- needs P(y|x).
    has-a-repeat: tractable exactly from concept_probs via P(y=1)=1-P(all distinct) (subset-DP over V).
    graph (conn/col3): the label marginal is #P-hard (network reliability / #proper-colorings), so it is
    NOT cheaply computable exactly -- only a sampling estimate. Reported as N/A here.

Usage: python ece_report.py DIR [DIR ...]
"""
import glob, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concept_acc import parse_meta, optimal_assignment, collect


def ece(conf, correct, n_bins=15):
    conf = np.asarray(conf, float); correct = np.asarray(correct, float)
    N = len(conf); edges = np.linspace(0, 1, n_bins + 1); e = 0.0
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.sum() > 0:
            e += m.sum() / N * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def concept_ece(cp, tc):
    """cp[N,ncell,V], tc[N,ncell] -> (concept_ECE up-to-relabel, concept_acc)."""
    V = cp.shape[-1]
    pred = cp.argmax(-1).reshape(-1).astype(np.int64)
    true = tc.reshape(-1).astype(np.int64)
    conf = cp.max(-1).reshape(-1)
    cm = np.zeros((V, V), np.int64); np.add.at(cm, (true, pred), 1)
    perm = optimal_assignment(cm)                        # perm[pred]->true
    correct = (perm[pred] == true)
    return ece(conf, correct), float(correct.mean())


def label_ece_hasrep(cp, true_label):
    """has-a-repeat label ECE: P(y=1)=1-P(all-distinct) via subset-DP over V symbols."""
    import torch
    p = torch.tensor(cp)                                 # [N,n,V]
    N, n, V = p.shape
    tgt = [[] for _ in range(V)]; src = [[] for _ in range(V)]
    for S in range(1 << V):
        for v in range(V):
            if S & (1 << v):
                tgt[v].append(S); src[v].append(S ^ (1 << v))
    dp = p.new_zeros(N, 1 << V); dp[:, 0] = 1.0
    for t in range(n):
        nd = p.new_zeros(N, 1 << V); pt = p[:, t]
        for v in range(V):
            nd[:, torch.tensor(tgt[v])] += dp[:, torch.tensor(src[v])] * pt[:, v:v + 1]
        dp = nd
    p_rep = (1.0 - dp.sum(1)).clamp(0, 1).numpy()        # P(y=1)
    pred = (p_rep > 0.5).astype(np.int64)
    conf = np.where(p_rep > 0.5, p_rep, 1 - p_rep)
    correct = (pred == np.asarray(true_label).reshape(-1))
    return ece(conf, correct)


def main():
    dirs = sys.argv[1:] or ["."]
    files = collect(dirs)
    from collections import defaultdict
    grp = defaultdict(list)                              # (task,method,K) -> list of (cece, lece_or_nan)
    skipped = 0
    for f in files:
        meta = parse_meta(f)
        if meta is None:
            skipped += 1; continue
        d = np.load(f); keys = set(d.files)
        if "concept_probs" not in keys or "true_concepts" not in keys:
            skipped += 1; continue
        cp = d["concept_probs"]; tc = d["true_concepts"]
        cece, _ = concept_ece(cp, tc)
        lece = np.nan
        task = meta[0]
        if task == "hasrep" and "true_label" in keys:
            try:
                lece = label_ece_hasrep(cp, d["true_label"])
            except Exception as ex:
                lece = np.nan
        grp[meta[:3]].append((cece, lece))
    print(f"\nscanned {len(files)} files, {skipped} skipped (no concept_probs/true_concepts)")
    print("concept ECE = up-to-relabeling; label ECE only for has-a-repeat (graph label marginal is #P-hard)\n")
    hdr = f"{'task':<8}{'method':<13}{'K':>4}{'seeds':>6}   {'concept_ECE':>16}   {'label_ECE(hasrep)':>18}"
    print(hdr); print("-" * len(hdr))
    for key in sorted(grp):
        task, method, K = key
        rows = grp[key]
        ce = np.array([r[0] for r in rows])
        le = np.array([r[1] for r in rows if not np.isnan(r[1])])
        ces = f"{ce.mean():.3f} +- {ce.std():.3f}"
        les = f"{le.mean():.3f} +- {le.std():.3f}" if len(le) else "N/A (#P-hard)"
        print(f"{task:<8}{method:<13}{K:>4}{len(rows):>6}   {ces:>16}   {les:>18}")


if __name__ == "__main__":
    main()
