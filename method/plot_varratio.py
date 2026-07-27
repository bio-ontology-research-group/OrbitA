"""Figure for P1.2: measured within-orbit variance vs perception sharpness. Two panels:
(a) removable fraction W/Var[V] vs sharpness t  -- the Prop-2 mechanism (variance to remove vanishes as
    perception sharpens); (b) absolute removable variance W = Var[V]-Var[O] vs t -- the |G|-scaling
    (bigger group -> more variance removed) across the connectivity V-sweep. Reads runs_varratio_norm/."""
import json, os, argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--json", default="runs_varratio_norm/varratio.json")
ap.add_argument("--out", default="varratio.pdf")
args = ap.parse_args()
d = json.load(open(args.json))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9))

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
_bb = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85)
_ar = lambda c: dict(arrowstyle="->", color=c, lw=1.0)
ax1.annotate("vanilla RLOO ${\\approx}6{\\times}$ noisier\nat the start: stalls at chance",
             xy=(0.1, 12.3), xytext=(0.145, 8.7), fontsize=6.2, ha="left", va="center",
             bbox=_bb, arrowprops=_ar("#b2182b"))
ax1.annotate("curves meet only once perception\nsharpens — which RLOO reaches\nonly at far higher sample cost",
             xy=(0.47, 10.4), xytext=(0.25, 3.4), fontsize=6.2, ha="left", va="center",
             bbox=_bb, arrowprops=_ar("#444444"))
ax1.set_xlabel("perception sharpness $t$ (0=uniform, 1=certain)")
ax1.set_ylabel("gradient variance")
ax1.set_title(r"(a) connectivity $V{=}10$", fontsize=9)
ax1.set_ylim(0, 14)
ax1.legend(fontsize=6.0, loc="upper right", framealpha=0.9)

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
ax2.set_xlabel("perception sharpness $t$ (0=uniform, 1=certain)")
ax2.set_ylabel(r"variance removed  $\mathrm{Var}[V]-\mathrm{Var}[O]$")
ax2.set_title(r"(b) $|G|$-scaling (same $|G|$ coincides)", fontsize=9)
ax2.legend(fontsize=5.8, loc="upper right", framealpha=0.9, ncol=1)

for ax in (ax1, ax2):
    ax.grid(alpha=0.3, lw=0.5)
    ax.set_xlim(0.08, 0.52)
fig.tight_layout()
fig.savefig(args.out, bbox_inches="tight")
print("wrote", args.out)
