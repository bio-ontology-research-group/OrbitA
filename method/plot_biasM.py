"""Figure for P1.4: finite-M SNIS bias vs the exact orbit average. Two panels.
(a) fixed group (V=5, |G|=120), bias vs M at three perception sharpnesses: the bias is largest when
    perception is uncertain (early training) and shrinks with M in every regime (consistency).
(b) fixed sharpness (t=0.3), V=5 (|G|=120) vs V=6 (|G|=720): a larger group needs more M for the same bias.
Reads runs_biasM_t0.15/, runs_biasM/ (t=0.3), runs_biasM_t0.5/."""
import json, argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="biasM.pdf")
args = ap.parse_args()

def load(d):
    return json.load(open(f"{d}/biasM.json"))
t015, t03, t05 = load("runs_biasM_t0.15"), load("runs_biasM"), load("runs_biasM_t0.5")

def xy(res, key):
    r = sorted(res[key]["rows"], key=lambda z: z["M"])
    return [z["M"] for z in r], [z["rel_bias"] for z in r]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9))

# (a) V=5, three sharpnesses
for res, lab, col in [(t015, "$t{=}0.15$ (early)", "#b2182b"),
                      (t03,  "$t{=}0.30$", "#ef8a62"),
                      (t05,  "$t{=}0.50$ (late)", "#2166ac")]:
    x, y = xy(res, "connV5")
    ax1.plot(x, y, "-o", color=col, ms=4, lw=1.5, label=lab)
ax1.set_title(r"(a) group fixed ($V{=}5$, $|G|{=}120$)", fontsize=9)
ax1.set_ylabel("relative bias  " + r"$\|\mathrm{E}[O_M]-O\|/\|O\|$")

# (b) t=0.3, two groups
for res_key, lab, col, mk in [(("connV5"), "$V{=}5$, $|G|{=}120$", "#2166ac", "o"),
                              (("connV6"), "$V{=}6$, $|G|{=}720$", "#b2182b", "s")]:
    x, y = xy(t03, res_key)
    ax2.plot(x, y, "-", color=col, marker=mk, ms=4, lw=1.5, label=lab)
ax2.set_title(r"(b) sharpness fixed ($t{=}0.3$)", fontsize=9)
ax2.set_ylabel("relative bias")

for ax in (ax1, ax2):
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"orbit samples $M$")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=6.8, framealpha=0.9)
    ax.set_ylim(0, None)
fig.tight_layout()
fig.savefig(args.out, bbox_inches="tight")
print("wrote", args.out)
