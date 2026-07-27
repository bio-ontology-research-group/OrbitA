"""Figure for P1.2: measured within-orbit variance vs perception sharpness. Two panels:
(a) removable fraction W/Var[V] vs sharpness t  -- the Prop-2 mechanism (variance to remove vanishes as
    perception sharpens); (b) absolute removable variance W = Var[V]-Var[O] vs t -- the |G|-scaling
    (bigger group -> more variance removed) across the connectivity V-sweep. Reads runs_varratio_norm/."""
import json, os, argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Rendered at column width (~3.35in), so the figure is generated at that size with true-size fonts
# (previously a 7in figure scaled to ~48%, halving all text). rh#25 (regenerate at final size).
plt.rcParams.update({"font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 5.5,
                     "ytick.labelsize": 5.5, "axes.titlesize": 7})

ap = argparse.ArgumentParser()
ap.add_argument("--json", default="runs_varratio_norm/varratio.json")
ap.add_argument("--out", default="varratio.pdf")
args = ap.parse_args()
d = json.load(open(args.json))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.4, 1.38))

# panel (a): vanilla RLOO variance Var[V] vs orbit-averaged variance Var[O] on the flagship task;
# the shaded gap between them is what orbit-averaging removes (Var[V]-Var[O] = within-orbit variance).
FLAG = "connV10"
rows = sorted(d[FLAG]["rows"], key=lambda r: r["acc"])
t = [r["acc"] for r in rows]
vV = [r["var_tot"] for r in rows]          # Var[V]  -- vanilla RLOO gradient variance
vO = [r["var_btw"] for r in rows]          # Var[O]  -- orbit-averaged gradient variance
ax1.fill_between(t, vO, vV, color="#f4a582", alpha=0.55, lw=0, label="removed by orbit-averaging")
ax1.plot(t, vV, "-", color="#b2182b", marker="s", ms=4, lw=1.6, label=r"vanilla RLOO  $\mathrm{Var}[V]$")
ax1.plot(t, vO, "-", color="#2166ac", marker="o", ms=4, lw=1.6, label=r"orbit-averaged  $\mathrm{Var}[O]$")
ax1.set_xlabel("perception sharpness $t$")
ax1.set_ylabel("gradient variance")
ax1.set_title(r"(a) connectivity $V{=}10$")
ax1.set_ylim(0, 14)
ax1.legend(fontsize=4.6, loc="upper right", framealpha=0.9)

# panel (b): reduction W = Var[V]-Var[O] vs t, colored BY GROUP SIZE. Rewards sharing a group (same V)
# coincide (within-orbit variance is program-independent at fixed |G|); the bands rise with |G| (the scaling).
SHOW = [("hasrep",  "has-a-repeat ($V{=}10$, $n{=}4$)", "#000000", "o", "-"),
        ("connV10", "connectivity $V{=}10$",            "#b2182b", "s", "-"),
        ("connV8",  "connectivity $V{=}8$",             "#ef8a62", "^", "-"),
        ("ham",     "Hamiltonicity $V{=}8$",            "#ef8a62", "P", "--"),
        ("connV6",  "connectivity $V{=}6$",             "#f4a582", "v", "-"),
        ("col3",    "3-colorability $V{=}6$",           "#f4a582", "D", "--"),
        ("bip",     "bipartiteness $V{=}6$",            "#f4a582", "x", ":")]
for key, lab, col, mk, ls in SHOW:
    rw = sorted(d[key]["rows"], key=lambda r: r["acc"])
    ax2.plot([r["acc"] for r in rw], [r["W"] for r in rw], ls, color=col, marker=mk, ms=4, lw=1.4, label=lab)
ax2.set_xlabel("perception sharpness $t$")
ax2.set_ylabel(r"variance removed")
ax2.set_title(r"(b) $|G|$-scaling")
ax2.legend(fontsize=4.0, loc="upper right", framealpha=0.9, ncol=1, handlelength=1.2)

for ax in (ax1, ax2):
    ax.grid(alpha=0.3, lw=0.5)
    ax.set_xlim(0.08, 0.52)
fig.tight_layout()
fig.savefig(args.out, bbox_inches="tight")
print("wrote", args.out)
