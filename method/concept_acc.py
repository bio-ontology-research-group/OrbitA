"""
Concept accuracy UP TO RELABELING for the saved `*_preds.npz` dumps.

NeSy perception is only identifiable up to a global permutation of the value-labels: a net that
consistently reads digit-3 images as "7" is a valid symmetric solution. So raw concept accuracy is
uninformative; the right quantity is accuracy under the SINGLE global permutation of the V value-labels
that best matches predicted concepts to the ground-truth concepts.

Given a directory of `*_preds.npz`, for each file:
  - predicted concepts = argmax over `concept_probs` (or `pred_concepts` if already stored),
  - true concepts      = `true_concepts`,
  - build the VxV confusion matrix (rows=true value, cols=predicted value) over all instances*positions,
  - solve the optimal assignment maximizing the trace (Hungarian via scipy if available, else greedy),
  - apply that permutation to predicted concepts and report accuracy.

Aggregate per (task, method, K): mean +- std concept accuracy over seeds, alongside the label accuracy
(pred_label vs true_label) already stored in the same file. Prints a clean table.

stdlib + numpy only (scipy optional, greedy fallback otherwise). Usage:
    python concept_acc.py DIR [DIR ...]        # scan each dir recursively for *_preds.npz
"""
import os
import re
import sys
import glob
import numpy as np


def optimal_assignment(conf):
    """Return a permutation `perm` (len V) mapping predicted-label -> true-label that maximizes
    the matched count sum(conf[perm[j], j]). Hungarian (scipy) if available; greedy fallback."""
    V = conf.shape[0]
    try:
        from scipy.optimize import linear_sum_assignment
        # maximize matched counts == minimize negative
        rows, cols = linear_sum_assignment(-conf)
        perm = np.empty(V, dtype=np.int64)
        perm[cols] = rows                       # perm[predicted col] = assigned true row
        return perm
    except Exception:
        # greedy: repeatedly take the largest remaining (true, pred) cell
        perm = -np.ones(V, dtype=np.int64)
        used_true = set()
        used_pred = set()
        order = np.argsort(conf, axis=None)[::-1]
        for flat in order:
            t, p = divmod(int(flat), V)
            if t in used_true or p in used_pred:
                continue
            perm[p] = t
            used_true.add(t); used_pred.add(p)
            if len(used_pred) == V:
                break
        # fill any leftovers (degenerate) with remaining labels
        rem_true = [t for t in range(V) if t not in used_true]
        for p in range(V):
            if perm[p] < 0:
                perm[p] = rem_true.pop()
        return perm


def concept_accuracy_up_to_relabeling(pred_concepts, true_concepts):
    """pred_concepts, true_concepts: integer arrays of identical shape [N, n_positions] (or flat).
    Returns (accuracy, V) where accuracy is under the best global value-permutation."""
    pred = np.asarray(pred_concepts).reshape(-1).astype(np.int64)
    true = np.asarray(true_concepts).reshape(-1).astype(np.int64)
    V = int(max(pred.max(), true.max())) + 1
    conf = np.zeros((V, V), dtype=np.int64)     # rows=true, cols=pred
    np.add.at(conf, (true, pred), 1)
    perm = optimal_assignment(conf)             # perm[pred_label] -> true_label
    mapped = perm[pred]
    return float((mapped == true).mean()), V


def load_preds(path):
    """Return dict with pred_concepts, true_concepts, label_acc (or None if fields missing)."""
    d = np.load(path)
    keys = set(d.files)
    if "true_concepts" not in keys:
        return None
    if "pred_concepts" in keys:
        pred_concepts = d["pred_concepts"]
    elif "concept_probs" in keys:
        pred_concepts = np.asarray(d["concept_probs"]).argmax(-1)
    else:
        return None
    true_concepts = d["true_concepts"]
    label_acc = None
    if "pred_label" in keys and "true_label" in keys:
        pl = np.asarray(d["pred_label"]).reshape(-1)
        tl = np.asarray(d["true_label"]).reshape(-1)
        if len(pl) == len(tl) and len(tl) > 0:
            label_acc = float((pl == tl).mean())
    return dict(pred_concepts=pred_concepts, true_concepts=true_concepts, label_acc=label_acc)


# --- filename -> (task, method, K, seed) parsers -----------------------------------------------
# graph_train:  runs_graph/{task}_{method}_K{K}_{loss}_b{beta}_seed{s}_preds.npz
#   task in {conn,col3}; method in {orbit,rloo,indecater}
# groupavg_rloo: runs_orbit/{tag}/preds/{method}_seed{s}.npz  with tag containing _K{K}_ ...
#   method in {rloo,indecater,rloo_orbit}; task = hasrep (from tag or default)
_GRAPH_RE = re.compile(
    r"(?P<task>conn|col3)_(?P<method>orbit|rloo|indecater)_K(?P<K>\d+)_.*?seed(?P<seed>\d+)_preds\.npz$")
_ORBIT_RE = re.compile(r"(?P<method>rloo_orbit|rloo|indecater|exact)_seed(?P<seed>\d+)\.npz$")
# tasks_nesydm:  runs_*/{task}_lr{lr}_K{K}[_M{M}{u|s}]_seed{s}_preds.npz
#   task in {repeat->hasrep, conn, col3, latin}; optional orbit tag _M{M}{u|s}
#   method = nesydm (M absent or 0) | nesydm+orbU (uniform) | nesydm+orbS (softmax)
_NESYDM_RE = re.compile(
    r"(?P<task>repeat|conn|col3|latin\d*)_lr[0-9eE.+-]+_K(?P<K>\d+)(?:_M(?P<M>\d+)(?P<w>[us]?))?"
    r"_seed(?P<seed>\d+)_preds\.npz$")
# latin_train (standalone): runs_latin/latin[n]_{method}_K{K}_seed{s}_preds.npz (n absent => order 4)
_LATIN_RE = re.compile(
    r"latin(?P<n>\d*)_(?P<method>rloo|orbita|indecater)_K(?P<K>\d+)_seed(?P<seed>\d+)_preds\.npz$")


def parse_meta(path):
    base = os.path.basename(path)
    m = _GRAPH_RE.search(base)
    if m:
        return m.group("task"), m.group("method"), int(m.group("K")), int(m.group("seed"))
    m = _LATIN_RE.search(base)
    if m:
        task = "latin" + (m.group("n") or "")            # latin (n=4) | latin5 | latin6
        return task, m.group("method"), int(m.group("K")), int(m.group("seed"))
    m = _NESYDM_RE.search(base)
    if m:
        task = "hasrep" if m.group("task") == "repeat" else m.group("task")
        M = m.group("M")
        if M is None or M == "0":
            method = "nesydm"
        else:
            method = "nesydm+orbU" if m.group("w") == "u" else "nesydm+orbS"
        return task, method, int(m.group("K")), int(m.group("seed"))
    m = _ORBIT_RE.search(base)
    if m:
        # K + task come from the parent tag dir, e.g. .../n4_K8_M16_bal/preds/rloo_seed0.npz
        tagdir = os.path.basename(os.path.dirname(os.path.dirname(path)))
        km = re.search(r"_K(\d+)", tagdir)
        K = int(km.group(1)) if km else -1
        task = tagdir.split("_")[0] if not tagdir.startswith("n") else "hasrep"
        return task, m.group("method"), K, int(m.group("seed"))
    return None


def collect(dirs):
    files = []
    for d in dirs:
        if os.path.isfile(d) and d.endswith(".npz"):
            files.append(d)
        else:
            files += glob.glob(os.path.join(d, "**", "*_preds.npz"), recursive=True)
            files += glob.glob(os.path.join(d, "**", "preds", "*.npz"), recursive=True)
    return sorted(set(files))


def main():
    dirs = sys.argv[1:] or ["runs_graph", "runs_orbit"]
    files = collect(dirs)
    if not files:
        print(f"no *_preds.npz found under: {dirs}")
        return
    # group[(task, method, K)] = list of (concept_acc, label_acc)
    groups = {}
    skipped = 0
    for f in files:
        meta = parse_meta(f)
        if meta is None:
            skipped += 1
            continue
        rec = load_preds(f)
        if rec is None:
            skipped += 1
            continue
        cacc, V = concept_accuracy_up_to_relabeling(rec["pred_concepts"], rec["true_concepts"])
        groups.setdefault(meta[:3], []).append((cacc, rec["label_acc"], V))

    print(f"\nscanned {len(files)} files, {skipped} skipped (unparsed/missing fields)")
    print("concept accuracy is UP TO RELABELING (best global value-permutation)\n")
    hdr = f"{'task':<8}{'method':<12}{'K':>4}{'seeds':>7}   {'concept_acc':>18}   {'label_acc':>16}   {'#conv>0.7':>9}"
    print(hdr)
    print("-" * len(hdr))
    for key in sorted(groups):
        task, method, K = key
        rows = groups[key]
        ca = np.array([r[0] for r in rows])
        la = np.array([r[1] for r in rows if r[1] is not None])
        ca_s = f"{ca.mean():.3f} +- {ca.std():.3f}"
        nconv = int((la > 0.7).sum()) if len(la) else 0
        la_s = f"{la.mean():.3f} +- {la.std():.3f}" if len(la) else "n/a"
        print(f"{task:<8}{method:<12}{K:>4}{len(rows):>7}   {ca_s:>18}   {la_s:>16}   {nconv}/{len(la):>2}")


if __name__ == "__main__":
    main()
