# Lifted exact WMC beats NeSyDM on symmetric (diffuse-reward) reasoning-shortcut tasks

*Result note — 2026-07-01. Companion to the AAAI-27 direction. Verified on real NeSyDM.*

## 1. The result

Task: **"has a repeat"** over `n` MNIST images — label = 1 if any two digits are equal.
The constraint couples all `n` objects and is invariant under renaming all digit values
(`S_10` on values) and permuting the objects (`S_n`). That symmetry makes the
sampling reward diffuse (Section 2) — this is the reasoning-shortcut structure.

Same task, same evaluation (per-image concept marginal → exact P(has-repeat) via a
subset-count DP); the **only** difference is the training/inference engine.

acc = label accuracy [0,1] higher better; ECE = calibration error [0,1] lower better.

| task (same NeSyDM code) | NeSyDM acc | NeSyDM ECE | lifted-exact acc | lifted ECE | cost/epoch |
|---|---|---|---|---|---|
| sum, n=2 (CONTROL, identifiable) | **0.967** | 0.006 | — | — | — |
| has-a-repeat, n=3 | 0.721 | 0.007 | 0.985 | 0.007 | — |
| **has-a-repeat, n=4** | **0.503** | 0.001 | **0.964** | 0.007 | NeSyDM 85s vs ours 3.5s |
| has-a-repeat, n=5 | 0.706 | 0.006 | 0.970 | 0.008 | — |

- **NeSyDM** = official diffusion model (van Krieken et al.), sampled RLOO gradient.
- **lifted-exact (ours)** = CNN perceptor + exact subset-count DP for
  `P(has-repeat) = 1 - P(all distinct)`, exact differentiable gradient.

Real NeSyDM **cannot learn has-a-repeat** (chance accuracy, and the loss diverges), while
the lifted exact circuit learns it (0.96) and is ~20-30x cheaper.

**Read acc and ECE together.** NeSyDM's ECE is excellent (0.001 at n=4) — but only because it
sits at chance and predicts P~0.5 for everything, so its confidence matches its (chance)
accuracy: it is **calibrated AT chance** (correctly "knows it doesn't know"), not doing well.
lifted-exact is **calibrated AND correct** (0.96 acc, ECE 0.007). A model that always predicts
0.5 on a 50/50 task is perfectly calibrated and useless — hence both columns are needed.

## 2. The real discriminator: informative vs diffuse sampling reward

NeSyDM estimates its gradient by **sampling** concept guesses and checking the constraint.
What decides whether this can learn is **not** how the output is structured ("decomposable"
into independent pieces or not) — a tempting but misleading axis, since `sum-of-2` is a
single, indivisible output and NeSyDM learns it fine. The real discriminator is whether the
reward is **informative** or **diffuse**:

- **Informative (sum-of-2):** the sum *pins* the digits (identifiable). A sampled pair that
  sums to `y` is evidence for the *specific* true digits → the gradient points to one
  solution → converges (concept 0.98).
- **Diffuse (has-a-repeat):** "two match" is satisfied by *any* consistent labeling (the
  `S_10` symmetry). A sample with a repeat rewards "these two agree" but says nothing about
  *which* digit → the gradient points many ways at once → never converges (0.50, diverges).

Two other axes affect sampling but are NOT what breaks has-a-repeat: constraint **arity**
(how many concepts are coupled) and **sparsity** (how rare satisfaction is). At n=4 about
half of random samples have a repeat, so the reward is not even sparse — it is **uninformative**.
The killer is the **symmetry** of the satisfying set, which is exactly the reasoning-shortcut
symmetry. That is what Section 3 makes precise.

## 3. What lifting identifies: the label, via the concept structure *up to symmetry*

Two different targets:

| target | identifiable on has-a-repeat? | does lifting help? |
|---|---|---|
| absolute concepts (which digit each image is — the *fiber*) | NO — `S_10` renaming is free | no (information absent) |
| concept structure up to symmetry (the *partition* / *orbit*: which images coincide) | **YES** | **YES — the win** |
| the label (a function of the partition) | **YES** | **YES** |

- **Latent concepts are unidentifiable**: nothing names a cluster "the 7". Both methods have
  concept-acc ~chance (lifted 0.14, NeSyDM 0.09). Lifting does not and cannot help here.
- **The label is learnable**: to answer has-a-repeat you need to detect **coincidence**
  (two images show the same digit, whatever it is) — the concept structure *up to the
  symmetry*, i.e. the partition of images into same-value groups. This partition is
  identifiable and determines the label. Lifted-exact's exact gradient makes same-digit
  images' beliefs overlap and recovers it; NeSyDM's sampled reward is too diffuse to.

This is exactly the HoTT / groupoid-cardinality picture: **the label lives at the level of
worlds-up-to-isomorphism (the quotient); the lifted circuit computes at that level, while
sampling gets lost in the fiber.** The symmetry that creates the reasoning shortcut is the
same symmetry the exact lifted circuit exploits.

## 4. Verification (all passed)

- NOT a sample-budget issue: NeSyDM used `loss_S = 1024` samples and still failed.
- NOT "just slow": 30 epochs → 0.497, with the loss DIVERGING (0.59 → 3.80).
- NOT a setup bug: the SAME code learns `sum` (n=2) to 0.96 / 0.98 (the control).
- Fair eval: concept-acc 0.093 confirms the NeSyDM perceptor is genuinely random.

## 5. Scaling study (Part A) and the learnability boundary

One CNN + exact lifted WMC, varying set size n. Two engines are compared for COST:
naive ground WMC (enumerate 10^n value-tuples) vs lifted WMC (a DP over a symmetry-invariant
state). acc [0,1] up; ECE [0,1] down.

| task | naive WMC | lifted WMC | learnable? | headline |
|---|---|---|---|---|
| has-a-repeat | O(P(10,n)) tractable | O(n*2^10) | yes (coincidence) | lifted 0.96 vs NeSyDM 0.50 |
| sum-of-n | O(10^n) -> wall n>=8 | O(n*9n) | yes (additive) | concept-acc 0.98->0.78 (n=4->12); naive INFEASIBLE n>=8 |
| parity-of-sum | O(10^n) -> wall | O(n) | NO (XOR) | lifted AND NeSyDM both 0.50 |

Three findings:
- **Feasibility at scale:** lifted WMC is polynomial and runs at every n; naive ground WMC is
  10^n and becomes INFEASIBLE at n>=8. Exact inference stays feasible at scale via lifting.
- **Learning:** lifted-exact learns the LEARNABLE tasks at all n (has-a-repeat; sum concept-acc
  0.78-0.98) where sampling (NeSyDM) fails.
- **Boundary:** neither exact nor sampled learns parity (XOR).

### Why parity can't be learned, and the others can
A task is learnable by gradient descent iff **each latent concept has a marginal correlation
with the label** that gives a gradient foothold.

- **parity = XOR** of the n "digit-is-odd" bits. Each digit has ZERO marginal correlation with
  the label (knowing one bit tells you nothing unless you know all others), so the true gradient
  per image is ~0 and the landscape is FLAT until all n are jointly correct. Exactness fixes the
  gradient *estimate* (noise), not the *landscape* -- so lifted-exact fails too (0.50).
- **sum-of-n** is ADDITIVE: each digit correlates strongly with the sum, so every image gets a
  direct per-digit gradient -> learnable at all n.
- **has-a-repeat** is COINCIDENCE detection: increasing the overlap of two same-digit beliefs
  raises P(repeat) continuously -> a smooth incremental foothold -> learnable.

**Where lifting/exactness helps:** it removes gradient noise, so it wins where the landscape is
GOOD but sampling is too noisy/diffuse to follow it (has-a-repeat: the reward is satisfied by many
symmetric labelings, scattering the sampled gradient; sum at large n: the reward sparsifies). It
CANNOT rescue a flat landscape (parity). This scopes the claim precisely and pre-empts over-claim.

### IMPORTANT framing: Part A is the MOTIVATION, not the lifted-WMC thesis
Part A's circuits are **exact WMC**. They are "lifted" only in the *weak* sense of summing over a
symmetry-invariant sufficient statistic (the used-value set, the running sum) -- which a
**propositional SDD (DeepProbLog) also does** for these tasks (the SDD width equals the
invariant-state count, ~2^10 for has-a-repeat). Consequences:
- Part A shows **EXACT WMC beats SAMPLING (NeSyDM)** -- the current SOTA's symmetry blind-spot.
  This is the MOTIVATION.
- Part A does **NOT** beat propositional exact: **DeepProbLog ties us on BOTH accuracy and
  calibration** (both are neural perceptor + exact WMC). Confirmed empirically at equal budget
  (3000 examples / 8 epochs, n=3): DeepProbLog label-acc **0.894**, ECE **0.023**; ours 0.817 /
  0.021 (DeepProbLog even slightly ahead on acc; ECE essentially identical). Our full-budget
  0.985 / 0.007 is *only* 10x more data. NeSyDM (sampling) sits at 0.721=majority. So the
  "lifted" label buys nothing over SDD here -- lifted WMC (WFOMC) is a faster *algorithm* for the
  *same* value as standard WMC, not a different quantity.
- The **distinctive claim -- lifted is POLYNOMIAL where the SDD is EXPONENTIAL -- is not shown in
  Part A.** It requires latent *binary* relations (unary-latent symmetric tasks have polynomial
  SDDs), i.e. Part B.

So: Part A = "sampling has a symmetry blind-spot that exact WMC fixes" (motivation). Part B = the
actual lifted-WMC contribution (lifted poly vs SDD exp on relational tasks).

Files: `parity_scale.py`, `sum_scale.py`, `dpl/dpl_hasrepeat.py` (hott-nesy-learning/method).

## 6. Files (repro)

- NeSyDM task: `neurosymbolic-diffusion/expressive/experiments/mnist_op/has_repeat.py`
  (`--task repeat|sum`, `--N` = set size). Run: `uv run python -m
  expressive.experiments.mnist_op.has_repeat --N 4 --epochs 10 --use_wandb False`.
- Lifted-exact: `hott-nesy-learning/method/lifted_hasrepeat.py`
  (`--n`). Run: `uv run lifted_hasrepeat.py --n 4 --epochs 10 --seeds 3`.

## 7. Next steps toward AAAI-27

1. Scale `n` (gap / cost advantage vs set size).
2. A second symmetric non-decomposable task (e.g. exactly-`k`-distinct; small relational).
3. NeSyDM's own sampling-based prediction as an extra fairness pass.
4. The mechanism theorem: why the sampled reward is diffuse under the constraint symmetry
   while the exact lifted gradient is informative (formalize Section 3).
5. Write-up: the lifted differentiable circuit + the empirical win + the theory.
   Refs: Van den Broeck et al. 2011 (lifted WMC / FO d-DNNF, in `resources/`),
   Niepert & Van den Broeck 2014 (exchangeability → tractability).
