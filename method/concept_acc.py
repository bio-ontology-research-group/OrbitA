import numpy as np, glob
from scipy.optimize import linear_sum_assignment

def cacc(pat, V):
    """concept accuracy up to the single best global value-permutation, per seed, mean over seeds."""
    accs = []
    for f in sorted(glob.glob(pat, recursive=True)):
        try:
            d = np.load(f)
        except Exception:
            continue
        if "concept_probs" not in d.files or "true_concepts" not in d.files:
            continue
        pred = np.asarray(d["concept_probs"]).argmax(-1).ravel()
        true = np.asarray(d["true_concepts"]).ravel()
        C = np.zeros((V, V))
        np.add.at(C, (pred.astype(int), true.astype(int)), 1)
        r, c = linear_sum_assignment(-C)               # best pred->true value matching
        accs.append(C[r, c].sum() / max(C.sum(), 1))
    return (round(float(np.mean(accs)), 3), len(accs)) if accs else (None, 0)

specs = {
 "conn V6 (K16)":  (6,  dict(rloo="runs_graph_stage2/conn_rloo_K16/*preds*.npz",
                             indecater="runs_graph_stage2/conn_indecater_K16/*preds*.npz",
                             orbit="runs_graph_orbit_M32/**/conn*K16*seed*.npz")),
 "conn V8 (K16)":  (8,  dict(rloo="runs_stage2/connV8_rloo_*/conn_rloo_K16_*seed*preds*.npz",
                             indecater="runs_stage2/connV8_indecater_*/conn_indecater_K16_*seed*preds*.npz",
                             orbit="runs_stage2/connV8_orbit_*/conn_orbit_K16_*seed*preds*.npz")),
 "conn V10 (K16)": (10, dict(rloo="runs_stage2/connV10_rloo_*/conn_rloo_K16_*seed*preds*.npz",
                             indecater="runs_stage2/connV10_indecater_*/conn_indecater_K16_*seed*preds*.npz",
                             orbit="runs_stage2/connV10_orbit_*/conn_orbit_K16_*seed*preds*.npz")),
 "has-a-repeat (K16)": (10, dict(rloo="runs_rerun_hasrep/base_lr3e-4_K16/**/rloo_seed*.npz",
                                 indecater="runs_rerun_hasrep/base_lr3e-4_K16/**/indecater_seed*.npz",
                                 orbit="runs_stage2_hasrep/K16/**/rloo_orbit_seed*.npz")),
 "col3 (K32)":     (6,  dict(rloo="runs_graph_stage2/col3_rloo_K32/*preds*.npz",
                             indecater="runs_graph_stage2/col3_indecater_K32/*preds*.npz",
                             orbit="runs_stage2/col3_orbit_*/col3_orbit_K32_*seed*preds*.npz")),
}
# NeSyDM provenance (tab:concept NeSyDM row). NeSyDM is reproduced via the public NeSyDM codebase +
# our adapter (see ../nesydm/README.md), so its per-instance preds live under the NeSyDM run tree, not the
# graph_train runs the specs above aggregate. The same cacc() (Hungarian, up-to-relabeling) computed there
# reproduces the paper cells (16 seeds each, K=16):
#   conn V6/V8/V10 : runs_nesydm_vsweep_seeds/  (tuned gamma_H=0.1, unconditional) -> 0.36 / 0.33 / 0.26
#   has-a-repeat   : runs_nesydm_hasrep_rerun/   (tuned gamma_H=0.01, exact_conditional) -> 0.51 +/- 0.36
#                    (bimodal: 6/16 seeds escape to ~0.97, the rest collapse to ~0.10)
NESYDM_PROV = {
    "conn V6 (K16)":      "runs_nesydm_vsweep_seeds/**/conn_*V6*seed*_preds.npz",   # -> 0.36
    "conn V8 (K16)":      "runs_nesydm_vsweep_seeds/**/conn_*V8*seed*_preds.npz",   # -> 0.33
    "conn V10 (K16)":     "runs_nesydm_vsweep_seeds/**/conn_*V10*seed*_preds.npz",  # -> 0.26
    "has-a-repeat (K16)": "runs_nesydm_hasrep_rerun/repeat_*seed*_preds.npz",       # -> 0.51
}

print("concept accuracy up to relabeling (mean over seeds, n):")
for name, (V, d) in specs.items():
    print(f"  {name:20s} " + "  ".join(f"{m}={cacc(p, V)}" for m, p in d.items()))
