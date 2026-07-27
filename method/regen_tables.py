"""Reproducible regeneration of tab:vsweep and tab:reach (mean, SD, escape fraction) from the saved
per-seed predictions, with an EXPLICIT provenance map (which run dir backs which cell). This makes the
reported numbers and the headline escape metric internally consistent and traceable (rh#9, rh#11).

Test accuracy per seed = (pred_label == true_label) from the best-val `*_preds.npz`. escape = fraction of
seeds with acc > 0.7. Read-only; prints a LaTeX-ready table and flags any missing cells.

Usage (run from the method/ dir on ibex, where the runs_* live):
  python regen_tables.py
"""
import glob, os, re, collections
import numpy as np

# provenance: (table, block, V, method) -> glob template with {K}
PROV = {
    # --- tab:vsweep: connectivity ---
    ('vsweep', 'V=6', 6, 'rloo'):      'runs_graph_stage2/conn_rloo_K{K}/*_preds.npz',
    ('vsweep', 'V=6', 6, 'indecater'): 'runs_graph_stage2/conn_indecater_K{K}/*_preds.npz',
    ('vsweep', 'V=6', 6, 'orbit'):     'runs_graph_orbit_M32/conn_K{K}/conn_orbit_K{K}_*seed*_preds.npz',
    ('vsweep', 'V=8', 8, 'rloo'):      'runs_stage2/connV8_rloo_*/conn_rloo_K{K}_*seed*_preds.npz',
    ('vsweep', 'V=8', 8, 'indecater'): 'runs_stage2/connV8_indecater_*/conn_indecater_K{K}_*seed*_preds.npz',
    ('vsweep', 'V=8', 8, 'orbit'):     'runs_stage2/connV8_orbit_*/conn_orbit_K{K}_*seed*_preds.npz',
    ('vsweep', 'V=10', 10, 'rloo'):      'runs_stage2/connV10_rloo_*/conn_rloo_K{K}_*seed*_preds.npz',
    ('vsweep', 'V=10', 10, 'indecater'): 'runs_stage2/connV10_indecater_*/conn_indecater_K{K}_*seed*_preds.npz',
    ('vsweep', 'V=10', 10, 'orbit'):     'runs_stage2/connV10_orbit_*/conn_orbit_K{K}_*seed*_preds.npz',
    # --- tab:reach: reachability (V=6) ---
    ('reach', 'L=3', 6, 'rloo'):      'runs_stage2/reachL3_rloo_*/reach_rloo_K{K}_*seed*_preds.npz',
    ('reach', 'L=3', 6, 'indecater'): 'runs_stage2/reachL3_indecater_*/reach_indecater_K{K}_*seed*_preds.npz',
    ('reach', 'L=3', 6, 'orbit'):     'runs_stage2/reachL3_orbit_*/reach_orbit_K{K}_*seed*_preds.npz',
    ('reach', 'L=4', 6, 'rloo'):      'runs_stage2/reachL4_rloo_*/reach_rloo_K{K}_*seed*_preds.npz',
    ('reach', 'L=4', 6, 'indecater'): 'runs_stage2/reachL4_indecater_*/reach_indecater_K{K}_*seed*_preds.npz',
    ('reach', 'L=4', 6, 'orbit'):     'runs_stage2/reachL4_orbit_*/reach_orbit_K{K}_*seed*_preds.npz',
}
KS_BASE = [8, 16, 32, 64, 128, 256]   # baselines run the full grid; orbit stops at 64


def label_acc(f):
    try:
        d = np.load(f)
    except Exception:
        return None
    if 'pred_label' not in d.files or 'true_label' not in d.files:
        return None
    return float((np.asarray(d['pred_label']) == np.asarray(d['true_label'])).mean())


def seed_of(f):
    m = re.search(r'seed(\d+)', os.path.basename(f))
    return int(m.group(1)) if m else -1


def cell(glob_tmpl, K):
    files = sorted(glob.glob(glob_tmpl.format(K=K)))
    accs = {}                                              # dedup by seed (keep first)
    for f in files:
        s = seed_of(f)
        if s in accs: continue
        a = label_acc(f)
        if a is not None: accs[s] = a
    a = list(accs.values())
    if not a: return None
    n = len(a); mean = sum(a) / n
    sd = (sum((x - mean) ** 2 for x in a) / n) ** 0.5
    esc = sum(1 for x in a if x > 0.7)
    return dict(mean=mean, sd=sd, esc=esc, n=n)


def concept_acc(glob_tmpl, K, V):
    """concept accuracy up to the best global value-permutation, mean over seeds (Hungarian)."""
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:
        return None
    files = sorted(glob.glob(glob_tmpl.format(K=K)))
    seen, accs = set(), []
    for f in files:
        s = seed_of(f)
        if s in seen: continue
        seen.add(s)
        try:
            d = np.load(f)
        except Exception:
            continue
        if 'concept_probs' not in d.files or 'true_concepts' not in d.files: continue
        pred = np.asarray(d['concept_probs']).argmax(-1).ravel().astype(int)
        true = np.asarray(d['true_concepts']).ravel().astype(int)
        C = np.zeros((V, V)); np.add.at(C, (pred, true), 1)
        r, c = linear_sum_assignment(-C)
        accs.append(C[r, c].sum() / max(C.sum(), 1))
    return float(np.mean(accs)) if accs else None


def general_mode(glob_pat, V):
    """Aggregate an arbitrary run set (label mean/SD/escape + concept acc). For reproduce.sh: run one
    config, point this at its *_preds.npz, and compare to the corresponding paper cell."""
    files = sorted(glob.glob(glob_pat))
    seen = {}
    for f in files:
        s = seed_of(f)
        if s in seen: continue
        a = label_acc(f)
        if a is not None: seen[s] = a
    la = list(seen.values())
    if not la:
        print(f'no *_preds.npz matched: {glob_pat}'); return
    n = len(la); mean = sum(la) / n
    sd = (sum((x - mean) ** 2 for x in la) / n) ** 0.5
    esc = sum(1 for x in la if x > 0.7)
    ca = concept_acc(glob_pat, 0, V) if V else None
    print(f'{glob_pat}')
    print(f'  label acc: {mean:.3f} +/- {sd:.3f}   escape: {esc}/{n}' +
          (f'   concept(up-to-relabel): {ca:.3f}' if ca is not None else ''))


import sys
if len(sys.argv) > 1:                                     # general mode: python regen_tables.py <glob> [V]
    general_mode(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    raise SystemExit

missing = []
for table in ['vsweep', 'reach']:
    print(f'\n===== tab:{table} =====')
    blocks = []
    for (t, b, V, m), tmpl in PROV.items():
        if t == table and b not in blocks: blocks.append(b)
    for b in blocks:
        print(f'-- {b} --')
        for m in ['rloo', 'indecater', 'orbit']:
            tmpl = PROV.get((table, b, {'V=6': 6, 'V=8': 8, 'V=10': 10, 'L=3': 6, 'L=4': 6}[b], m))
            if tmpl is None: continue
            parts = []
            for K in KS_BASE:
                c = cell(tmpl, K)
                if c is None:
                    parts.append(f'K{K}:   --   ')
                    if m != 'orbit' or K <= 64:            # orbit legitimately stops at K64
                        missing.append((table, b, m, K))
                else:
                    parts.append(f"K{K}:{c['mean']:.2f}\\sd{{{c['sd']:.2f}}}^{{{c['esc']}/{c['n']}}}")
            print(f'   {m:10s} ' + ' '.join(parts))

print('\n===== MISSING (a baseline/orbit cell with no run) =====')
for t, b, m, K in missing:
    print(f'  tab:{t} {b} {m} K{K}')
print(f'total missing: {len(missing)}')
