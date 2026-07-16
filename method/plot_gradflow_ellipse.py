"""Overlay variant with covariance ellipses: light scatter of both clouds plus 1-sigma/2-sigma
covariance ellipses (small blue OrbitA nested inside wide red vanilla), g* arrow. Fills the panel and
makes the ~4x-tighter spread explicit. Same projection/normalization as plot_gradflow.py."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

d = np.load("c3_gradflow.npz")
S = len([k for k in d.files if k.startswith("gstar_seed")])
van, orb = [], []
for s in range(S):
    g = d[f"gstar_seed{s}"].reshape(-1); gn = np.linalg.norm(g) + 1e-30
    van.append(d[f"vanilla_seed{s}"] / gn); orb.append(d[f"orbit_seed{s}"] / gn)
van = np.concatenate(van); orb = np.concatenate(orb)
cos_v = float(np.asarray(d["cos_vanilla_mean"]).reshape(-1).mean())
cos_o = float(np.asarray(d["cos_orbit_mean"]).reshape(-1).mean())


def cov_ellipse(ax, pts, col, nsig):
    mu = pts.mean(0); cov = np.cov(pts.T)
    vals, vecs = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
    w, h = 2 * nsig * np.sqrt(vals[::-1])
    e = Ellipse(mu, w, h, angle=ang, fill=False, edgecolor=col, lw=1.8, zorder=4)
    ax.add_patch(e); return e


ylim = np.percentile(np.abs(van[:, 1]), 92) * 1.05
fig, ax = plt.subplots(figsize=(3.4, 3.0))
ax.axhline(0, color="0.9", lw=0.6, zorder=0)
ax.scatter(van[:, 0], van[:, 1], s=5, alpha=0.10, color="#c0392b", edgecolors="none", zorder=1)
ax.scatter(orb[:, 0], orb[:, 1], s=5, alpha=0.16, color="#1f6fb2", edgecolors="none", zorder=2)
for ns in (1, 2):
    cov_ellipse(ax, van, "#c0392b", ns); cov_ellipse(ax, orb, "#1f6fb2", ns)
ax.annotate("", xy=(1, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color="black", lw=1.8), zorder=5)
ax.text(1.06, 0.06 * ylim, r"$g^\star$", fontsize=11)
# proxy legend handles
ax.plot([], [], color="#c0392b", lw=1.8, label=rf"Vanilla RLOO ($\cos{{=}}{cos_v:.2f}$)")
ax.plot([], [], color="#1f6fb2", lw=1.8, label=rf"OrbitA ($\cos{{=}}{cos_o:.2f}$)")
ax.set_xlim(-0.3 * ylim, max(1.5, 0.42 * ylim)); ax.set_ylim(-ylim, ylim)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel(r"along $g^\star$ (signal)", fontsize=8.5)
ax.set_ylabel("orthogonal (noise)", fontsize=8.5)
ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9, handletextpad=0.5)
plt.tight_layout(pad=0.3)
plt.savefig("gradflow_ellipse.pdf", bbox_inches="tight")
print("saved gradflow_ellipse.pdf")
