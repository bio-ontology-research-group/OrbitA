"""Figure for P1.2: within-orbit variance removed by orbit-averaging vs perception sharpness, colored by
group size. Rewards sharing a group (same V) coincide (within-orbit variance is program-independent at
fixed |G|); the bands rise with |G| (the scaling). Reads runs_varratio_norm/."""
import json, os, argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Rendered at column width with true-size fonts (rh#25: regenerate at final size). Single |G|-scaling panel.
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                     "ytick.labelsize": 6})

ap = argparse.ArgumentParser()
ap.add_argument("--json", default="runs_varratio_norm/varratio.json")
ap.add_argument("--out", default="varratio.pdf")
args = ap.parse_args()
d = json.load(open(args.json))

fig, ax = plt.subplots(1, 1, figsize=(3.4, 1.75))

# reduction W = Var[V]-Var[O] vs t, colored BY GROUP SIZE. Rewards sharing a group (same V) coincide
# (within-orbit variance is program-independent at fixed |G|); the bands rise with |G| (the scaling).
SHOW = [("hasrep",  "has-a-repeat ($V{=}10$, $n{=}4$)", "#000000", "o", "-"),
        ("connV10", "connectivity $V{=}10$",            "#b2182b", "s", "-"),
        ("connV8",  "connectivity $V{=}8$",             "#ef8a62", "^", "-"),
        ("ham",     "Hamiltonicity $V{=}8$",            "#ef8a62", "P", "--"),
        ("connV6",  "connectivity $V{=}6$",             "#f4a582", "v", "-"),
        ("col3",    "3-colorability $V{=}6$",           "#f4a582", "D", "--"),
        ("bip",     "bipartiteness $V{=}6$",            "#f4a582", "x", ":")]
for key, lab, col, mk, ls in SHOW:
    rw = sorted(d[key]["rows"], key=lambda r: r["acc"])
    ax.plot([r["acc"] for r in rw], [r["W"] for r in rw], ls, color=col, marker=mk, ms=4, lw=1.4, label=lab)
ax.set_xlabel("perception sharpness $t$")
ax.set_ylabel(r"variance removed  $\mathrm{Var}[V]-\mathrm{Var}[O]$")
ax.legend(fontsize=5.6, loc="upper right", framealpha=0.9, ncol=1)
ax.grid(alpha=0.3, lw=0.5)
ax.set_xlim(0.08, 0.52)
fig.tight_layout(pad=0.3)
fig.savefig(args.out, bbox_inches="tight")
print("wrote", args.out)
