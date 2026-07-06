# External-validity plan — RSBench MNISTLogic (MNLogic)

*Scope-A external benchmark (C1: collapse-rate grows with |G|). Scoped 2026-07-03. RSBench cloned on
workstation at `~/Git/rsbench-code/` (rssgen = task/data generation, rsscount = countrss for |G|,
rsseval = training/eval harness).*

## Why MNLogic fits (and MNAdd does not)
MNISTLogic's label is a **logic formula (XOR / CNF) over MNIST-digit bits** — invariant under a
value-relabeling / bit-symmetry group, so it is `S_V`-compatible: exactly the symmetric-reward
setting our orbit-averaging addresses. MNAdd's label is a SUM, invariant only under a
sum-preserving group (not `S_V`), so orbit-averaging over `S_V` does not apply — MNAdd is NOT the fit.

## Generation (rssgen)
`cd ~/Git/rsbench-code/rssgen && python -m rssgen examples_config/xor.yml xor <OUT>` generates
MNISTLogic. The `xor.yml` config controls #bits / formula → this is the knob that sets the number of
reasoning-shortcut solutions (our |G| axis). Generate a small ladder of configs with increasing
symmetry.

## Quantifying |G| (rsscount = countrss)
`rsscount/gen-rss-count.py` + `count-amc.py` do (weighted) model counting of the CNF to count RS
solutions. Run per config → this is the x-axis (|G|) for the collapse-rate figure, replacing our
synthetic `V!` proxy with RSBench's own formal count. This is the key external-validity move: same
figure (escape-rate vs |G|), independent benchmark + independent |G| metric.

## Experiment
For each config on the ladder: train **vanilla RLOO vs orbit-averaged RLOO** (our `groupavg_rloo.py`
method, adapted to the MNISTLogic data loader) over N seeds; measure escape/collapse rate; plot vs
countrss |G|. Expect: vanilla collapse-rate rises with |G|, orbit stays reliable — reproducing the
Stage-1 figure on an established benchmark.

## Build steps (not yet done)
1. Generate a 3–4 point config ladder (xor.yml variants) + run countrss on each → |G| values.
2. Write a thin adapter: RSBench MNISTLogic images/labels -> the tensor format `groupavg_rloo.py`
   expects (or port the orbit-averaged `rloo_loss` into rsseval's training loop).
3. Run vanilla vs orbit, N seeds, per config; save per-instance preds + logs (hygiene).
4. Compute escape-rate; make the escape-rate-vs-|G| plot. Add as the external-validity result to C1.

## VALIDATED SETUP (2026-07-04, on ibex, CPU-only) — pipeline confirmed working
Env (two uv venvs, py3.10; skip Blender-only `bpy`/`mathutils` — not needed for MNISTLogic):
- gen: `rsbench-code/rssgen/.venv-rssgen` (sympy 1.10.1, numpy 1.21.6, matplotlib 3.5.3,
  python-mnist, joblib, tqdm, pillow, **pyyaml** [missing from requirements.txt]).
- count: `rsbench-code/rsscount/.venv-rsscount` (pyeda 0.29.0, pyapproxmc 4.1.24, scikit-learn, numpy).
Generate: `python -m rssgen examples_config/xor_ibex.yml xor <OUT> --n_samples N` (xor_ibex.yml = xor.yml
with ABSOLUTE `mnist_path` → reuse `neurosymbolic-diffusion/data/MNIST/raw`). Out: `mnlogic_data/`.

**Data format (for the adapter):** per-split dirs `train/ val/ test/ ood/`, each with paired
`{i}.png` + `{i}.joblib`. Image = **RGBA uint8, 28 × (28·n_digits)** (n_digits=3 → 28×84), a horizontal
strip of 28×28 MNIST tiles, grayscale (imsave cmap=gray). **Loader: convert to L / one channel, slice
into n_digits 28×28 tiles.** `.joblib` = dict `{"label": bool, "meta": {"concepts": [bool,...]}}` —
per-digit bits (each rendered as a handwritten '0'/'1'); `label = logic(concepts)`. Train label-balanced
~50/50. `combinations_in_distribution` picks the ID concept-worlds; other worlds go to `ood/`
(strings read MSB→a, e.g. "001"=(a,b,c)=(F,F,T)).

**countrss (|G|):** `gen-rss-count.py` counts RS solutions = |G|. `-E` = exact enumerate (small only);
README's positional `cnf and.cnf` is stale → use `cnf -f FILE`. Validation: `xor -n 3 -E` → 24. ✓

**|G| ladder — knob = the `logic` formula** (keep n_digits=3 so the loader is unchanged; just swap the
`logic:` line and regenerate). Measured exact |G| (no concept sup):

| rung | logic | \|G\| |
|---|---|---|
| 1 | `Or(And(a,b), Not(c))` (default) | **2** |
| 2 | `And(a, And(b, c))` | **6** |
| 3 | `And(a, b)` | **8** |
| 4 | `Xor(a, Xor(b, c))` | **24** |

(Default config is LOW-symmetry |G|=2. XOR n=2→3 is 4→24; scale |G| further by raising n_digits with a
parity formula. Use `count-amc.py` for approximate counts of large tasks.) countrss per rung:
`gen-rss-count.py cnf -f <formula>.cnf -E` (or `xor -n 3 -E` for rung 4).

## RESULT (2026-07-04) — orbit-averaging does NOT cleanly transfer to MNLogic parity (important)
Ran our clean method (mnlogic_train.py) on the parity rung `xor3` (7 ID worlds + 1 OOD, 5000 train,
8 epochs, 8 seeds). Metric = test label_acc (escape) + concept_acc_modG (clean-solution quality).

- **flip-group sizes are tiny/trivial for most formulas:** or_and_notc=1, and3=1, and2=2, xor3=4.
  So orbit-averaging (over the label-preserving bit-flip group) is a NO-OP except on parity. The clean
  reward-symmetry group for these formulas is NOT rich like has-a-repeat's S_V.
- **xor3, beta=0:** both vanilla and orbit are BIMODAL (label_acc swings 0.0–1.0), roughly equal means
  (~0.63 vs ~0.67). When ORBIT escapes it lands CLEAN (concept_acc_modG ~1.0); vanilla escapes messy
  (~0.58). But orbit is NOT more reliable (also total-collapses).
- **xor3, beta=0.05 (entropy):** orbit collapses ALL seeds to label_acc ~0.50 (chance). Entropy+orbit
  over-regularizes: averaging over the even-flip group removes the model's ability to COMMIT to a
  flip-representative, and parity needs that commitment. So orbit HURTS here.

**Why (the real finding):** orbit-averaging helps when the symmetry group is ORTHOGONAL to the
label-relevant structure (has-a-repeat: label depends only on the S_V-invariant partition, so averaging
over S_V removes nuisance without removing signal). For PARITY the flip symmetry is ENTANGLED with the
label (odd flips invert it), so averaging over it destroys the signal the model must commit to. => Our
orbit-averaging is NOT a general fix for all symmetric-reward tasks; its applicability depends on
symmetry⊥label. MNLogic-parity is the wrong-fit case. This reshapes the paper's scope claim.

**Caveats (keep preliminary):** single rung (parity), my flip-group orbit construction (≠ countrss |G|
notion), 8 epochs / 5000 samples, one world-restriction choice. Not a definitive rejection, but a
strong signal that MNLogic-parity is not the clean external-validity home we hoped.

## GRADIENT-DIRECTION DIAGNOSTIC (2026-07-05) — the real reason parity fails, orthogonality RETRACTED
FZ (reviewer-2) showed the earlier "orthogonality/entangled" explanation was wrong: parity's label IS
invariant under its symmetry group (even-bit-flips) just as has-a-repeat's is under value relabeling, so
"symmetry vs label" does not separate the working from the failing case. So we measured the actual
mechanism (cosine between the sampled RLOO gradient and the EXACT gradient, added to mnlogic_train.py
`grad_diag`, exact P(label) by enumerating all 2^n worlds):

| task | vanilla cos-to-exact | orbit helps? |
|---|---|---|
| has-a-repeat | **0.11** (badly misdirected) | YES (orbit realigns → escape) |
| parity (xor3) | **~0.99–1.00** (already aligned) | NO |

**The real, measured condition:** orbit-averaging fixes the collapse only when the collapse is caused by
the SAMPLING ESTIMATOR misdirecting (large angle between sampled and exact gradient). On parity the
sampled gradient already tracks the exact gradient (cos ~1.0), so there is nothing for orbit-averaging
to correct — which is exactly why it did not help (and, with entropy, can even hurt). The parity
difficulty (label_acc bimodal 0/0.5/1) is NOT an estimator-direction problem; it is elsewhere (the task
is degenerate: 1 bit of supervision over 3 hidden bits, each marginally uniform given parity).

This replaces the retracted orthogonality claim with a **measurable, mechanistically-grounded** statement
verified on both tasks. Caveat (avoid re-overclaiming): only 2 tasks so far; frame as "orbit-averaging
corrects estimator misdirection; has-a-repeat has it, parity does not," not as a proven universal law.

## SPECTRUM EXPERIMENT (2026-07-05) — benefit tracks misalignment across |G|
has-a-repeat, n=4, vary value support V (|G|=V!), 10 seeds, groupavg_rloo (rloo vs rloo_orbit, beta
0.01 anneal). Per V: vanilla epoch-1 cosine-to-exact, escape rate (label_acc>0.7), orbit escape rate.

| V | \|G\|=V! | vanilla cos | vanilla escape | orbit escape | benefit |
|---|---|---|---|---|---|
| 4 | 24 | 0.998 | 100% | 100% | +0% |
| 5 | 120 | 0.996 | 100% | 100% | +0% |
| 6 | 720 | 0.954 | 100% | 100% | +0% |
| 7 | 5040 | 0.631 | 90% | 90% | +0% |
| 8 | 40320 | 0.836 | 80% | 100% | +20% |
| 9 | 362880 | 0.577 | 80% | 100% | +20% |
| 10 | 3.6M | 0.561 | 70% | 100% | +30% |

Vanilla cosine falls as |G| grows (0.998→0.56); orbit-averaging's escape benefit appears exactly where
the cosine has dropped and vanilla degrades (V>=8): orbit holds 100% while vanilla falls to 70-80%.
Supports the theory prediction (benefit = within-orbit variance) as a PREDICTIVE diagnostic. Honest:
directionally clear but noisy (cosine non-monotone at V=7/8; V=7 low-cosine-yet-no-benefit = 1 seed
noise). More seeds would tighten. Sweep/agg scripts: method/spectrum_sweep.sh, ~/logs/agg_spectrum.py
(workstation), data ~/logs/spectrum.csv. Theory: paper Section~\ref{sec:theory} + lean/OrbitRB.lean.

## TIER-1 #2 CONFIRMED (2026-07-06) — ge3distinct benefits in the VALIDATED harness
New task **ge3distinct** (y=1 iff the n=4 digits show >=3 distinct values; S_V-invariant, threshold-2 on
coincidence count, theoretically HARDER than has-a-repeat's threshold-1 "any coincidence").

Screen (spectrum_tasks.py cosine): ge3distinct vanilla cosine drops with V (0.998@V4 -> ~0.05-0.15@V10),
LOWER than has-a-repeat (~0.56@V10) -> predicts MORE misdirection/benefit. Matches the complexity arg.

First escape attempt used a PARALLEL harness (spectrum_tasks.py escape mode) that FAILED its own control
(has-a-repeat orbit only ~75% vs validated 100%) -> numbers untrustworthy. **Lesson: always run the
control; a parallel reimpl of the orbit loss diverged on hyperparams (n_sets 20k vs 30k, sampler).**
Fixed by PORTING ge3distinct into the validated groupavg_rloo (--task flag; has-a-repeat path byte-identical).

Validated harness (n=4, 10 seeds, 6 ep, K64 M16, beta0.01 anneal, balanced; escape = label_acc>0.7):

| task | vanilla escape | orbit escape | Δ |
|---|---|---|---|
| has-a-repeat V=10 (control) | 60% | 100% | reproduces ✓ |
| ge3distinct V=8 | 70% | 100% | +30pp |
| ge3distinct V=10 | 40% | 80% | +40pp |

Orbit clearly helps ge3distinct, MORE at higher V (tracks the cosine drop). ge3distinct harder than
has-a-repeat (orbit 80% vs 100% at V=10; vanilla more misdirected 40% vs 60%) — as complexity predicts.
Necessity 2x2 ablation (has-a-repeat V=10, 10 seeds, escape=label_acc>0.7):
|            | vanilla | orbit |
| beta=0     | 0%      | 40%   |
| beta=0.01  | 60%     | 100%  |
Neither alone suffices: entropy-only 60% (unreliable), orbit-only 40%, BOTH 100%, neither 0%. Same shape
on ge3distinct V=8 (50/70/70/100). So the entropy stabilizer is necessary but NOT sufficient; orbit-
averaging is the ingredient that turns partial into reliable escape. Data: runs_orbit/{,ge3distinct_}
n4_K64_M16[_V8]_bal[_b0.01anneal] on workstation. -> paper Method section (sec:method).

## Open question for FZ
Adapter direction: (a) bring MNISTLogic data INTO our `groupavg_rloo.py` harness (keeps our clean
orbit implementation; more data-plumbing), or (b) graft orbit-averaged `rloo_loss` INTO rsseval's
trainer (uses RSBench's official pipeline; more faithful to the benchmark). (b) is more convincing
for reviewers; (a) is faster to stand up.
