"""M-sweep evidence figure: escape fraction vs number of orbit samples M, per task, showing the per-task
saturation plateau (has-a-repeat by M=16, the graph tasks by M=32). Backs the "we set M per task at the
plateau" claim in the Experiments setup.

Escape fractions are disk-verified (16 seeds each):
  has-a-repeat K=8 : runs_msweep_hasrep/n4_K8_M*_bal/preds/   (workstation)
  connectivity     : runs_msweep_conn_canon/K{8,16}_M*/        (ibex, patience 120 / 1000 ep)
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = np.array([1, 2, 4, 8, 16, 32, 64])
# escape fraction (>0.7 test balanced acc) over 16 seeds
hasrep_K8 = np.array([7, 11, 13, 15, 16, 16, 16]) / 16.0
conn_K8   = np.array([1/14, 0/16, 1/16, 1/16, 6/16, 11/16, 12/16])
conn_K16  = np.array([1, 3, 2, 5, 11, 13, 13]) / 16.0

fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.plot(M, hasrep_K8, "o-", color="#1f6fb2", label="has-a-repeat ($K{=}8$)")
ax.plot(M, conn_K16, "s-", color="#c0392b", label="connectivity ($K{=}16$)")
ax.plot(M, conn_K8, "^--", color="#e08e3c", label="connectivity ($K{=}8$)")
ax.axvline(16, color="0.75", lw=0.8, ls=":")
ax.axvline(32, color="0.75", lw=0.8, ls=":")
ax.set_xscale("log", base=2)
ax.set_xticks(M); ax.set_xticklabels([str(m) for m in M])
ax.set_xlabel("orbit samples $M$"); ax.set_ylabel("escape fraction (of 16)")
ax.set_ylim(-0.03, 1.03)
ax.legend(fontsize=7.5, loc="lower right", framealpha=0.9)
ax.grid(True, which="major", axis="y", color="0.9", lw=0.6)
plt.tight_layout(pad=0.3)
plt.savefig("msweep.pdf", bbox_inches="tight")
print("saved msweep.pdf")
