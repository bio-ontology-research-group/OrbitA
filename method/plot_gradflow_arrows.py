"""Arrow/quiver variant of the gradient-flow figure: a subsample of real gradients drawn as arrows from
the origin (g* in black), so direction/alignment is explicit. Full 1200 draws would be unreadable, so we
subsample per panel. Same projection/normalization as plot_gradflow.py."""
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

rng = np.random.default_rng(0)
n = 24
iv = rng.choice(len(van), n, replace=False); io = rng.choice(len(orb), n, replace=False)
ylim = np.percentile(np.abs(van[:, 1]), 92) * 1.1
xlim = (-0.35 * ylim, max(1.4, 0.45 * ylim))

fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharex=True, sharey=True)
for ax, cloud, idx, title, col, cos in [
        (axes[0], van, iv, "Vanilla RLOO", "#c0392b", cos_v),
        (axes[1], orb, io, r"OrbitA ($M{=}16$)", "#1f6fb2", cos_o)]:
    ax.axhline(0, color="0.9", lw=0.6, zorder=0)
    for i in idx:
        ax.annotate("", xy=(cloud[i, 0], cloud[i, 1]), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, alpha=0.55), zorder=1)
    ax.annotate("", xy=(1, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=2.2), zorder=3)
    ax.text(1.04, 0.05 * ylim, r"$g^\star$", fontsize=11)
    ax.set_title(title + "\n" + rf"$\cos(\hat g, g^\star)={cos:.2f}$", fontsize=9.5)
    ax.set_xlim(*xlim); ax.set_ylim(-ylim, ylim)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(r"along $g^\star$ (signal)", fontsize=8.5)
axes[0].set_ylabel(r"orthogonal (noise)", fontsize=8.5)
plt.tight_layout(pad=0.4)
plt.savefig("gradflow_arrows.pdf", bbox_inches="tight")
print(f"saved gradflow_arrows.pdf ; {n} arrows/panel of {len(van)} draws")
