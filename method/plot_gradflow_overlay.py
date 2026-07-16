"""Single-panel overlay of the gradient-flow figure: OrbitA's tight cloud nested inside vanilla RLOO's
wide one, same axes, g* arrow. Fills the space (no empty second panel) and shows the variance/direction
difference directly. Same projection/normalization as plot_gradflow.py."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = np.load("c3_gradflow.npz")
S = len([k for k in d.files if k.startswith("gstar_seed")])
van, orb = [], []
for s in range(S):
    g = d[f"gstar_seed{s}"].reshape(-1); gn = np.linalg.norm(g) + 1e-30
    van.append(d[f"vanilla_seed{s}"] / gn); orb.append(d[f"orbit_seed{s}"] / gn)
van = np.concatenate(van); orb = np.concatenate(orb)
cos_v = float(np.asarray(d["cos_vanilla_mean"]).reshape(-1).mean())
cos_o = float(np.asarray(d["cos_orbit_mean"]).reshape(-1).mean())

ylim = np.percentile(np.abs(van[:, 1]), 92) * 1.05
fig, ax = plt.subplots(figsize=(3.4, 3.0))
ax.axhline(0, color="0.9", lw=0.6, zorder=0)
ax.scatter(van[:, 0], van[:, 1], s=6, alpha=0.13, color="#c0392b", edgecolors="none", zorder=1,
           label=rf"Vanilla RLOO ($\cos{{=}}{cos_v:.2f}$)")
ax.scatter(orb[:, 0], orb[:, 1], s=6, alpha=0.32, color="#1f6fb2", edgecolors="none", zorder=2,
           label=rf"OrbitA ($\cos{{=}}{cos_o:.2f}$)")
ax.annotate("", xy=(1, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color="black", lw=1.8), zorder=3)
ax.text(1.06, 0.05 * ylim, r"$g^\star$", fontsize=11)
ax.set_xlim(-0.3 * ylim, max(1.5, 0.42 * ylim)); ax.set_ylim(-ylim, ylim)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel(r"along $g^\star$ (signal)", fontsize=8.5)
ax.set_ylabel("orthogonal (noise)", fontsize=8.5)
ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9, handletextpad=0.2, markerscale=2.2)
plt.tight_layout(pad=0.3)
plt.savefig("gradflow_overlay.pdf", bbox_inches="tight")
print("saved gradflow_overlay.pdf")
