"""
Gradient-flow figure from real extracted gradients (method/c3_gradflow.npz).

Two panels, vanilla RLOO vs OrbitA, in the shared 2D projection (axis 1 = exact-gradient direction,
axis 2 = leading noise PC). Per seed the vectors are normalized by |g*| so g* sits at (1,0); the clouds
are pooled across seeds. Same axis limits for both panels, so OrbitA's ~4x-tighter, better-aligned cloud
is visible directly. This visualizes Propositions 2-3 and the cosine diagnostic (0.09 -> 0.48).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = np.load("c3_gradflow.npz")
S = len([k for k in d.files if k.startswith("gstar_seed")])

van, orb = [], []
for s in range(S):
    g = d[f"gstar_seed{s}"].reshape(-1)          # [2]
    gn = np.linalg.norm(g) + 1e-30
    van.append(d[f"vanilla_seed{s}"] / gn)       # [N,2], g* -> (1,0)
    orb.append(d[f"orbit_seed{s}"] / gn)
van = np.concatenate(van); orb = np.concatenate(orb)
cos_v = float(np.asarray(d["cos_vanilla_mean"]).reshape(-1).mean())
cos_o = float(np.asarray(d["cos_orbit_mean"]).reshape(-1).mean())

ylim = np.percentile(np.abs(van[:, 1]), 99) * 1.15
xlim = (-0.25 * ylim, max(1.4, 0.35 * ylim))

fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharex=True, sharey=True)
for ax, cloud, title, col, cos in [
        (axes[0], van, "Vanilla RLOO", "#c0392b", cos_v),
        (axes[1], orb, r"OrbitA ($M{=}16$)", "#1f6fb2", cos_o)]:
    ax.axhline(0, color="0.85", lw=0.6, zorder=0)
    ax.scatter(cloud[:, 0], cloud[:, 1], s=4, alpha=0.20, color=col, edgecolors="none", zorder=1)
    ax.annotate("", xy=(1, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.7), zorder=3)
    ax.text(1.03, 0.04 * ylim, r"$g^\star$", fontsize=11)
    ax.set_title(title + "\n" + rf"$\cos(\hat g, g^\star)={cos:.2f}$", fontsize=9.5)
    ax.set_xlim(*xlim); ax.set_ylim(-ylim, ylim)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(r"along $g^\star$ (signal)", fontsize=8.5)
axes[0].set_ylabel(r"orthogonal (noise)", fontsize=8.5)
plt.tight_layout(pad=0.4)
plt.savefig("gradflow.pdf", bbox_inches="tight")
print(f"saved gradflow.pdf ; seeds={S} ; noise-axis std: vanilla {van[:,1].std():.2f}, "
      f"orbit {orb[:,1].std():.2f} (ratio {van[:,1].std()/orb[:,1].std():.1f}x) ; cos {cos_v:.2f}->{cos_o:.2f}")
