# Reframe: orbit-averaging as a symmetry-exploiting, compute-efficient RB estimator

Branch `orbit-vs-indecater-scale`. New research question after the fair, grounded baseline comparison
dissolved the original "collapse / orbit rescues" narrative.

## What killed the original claim (2026-07-06)
Grounding IndeCateR on its source (paper Eq 3.5 + `ML-KULeuven/catlog`, cloned `~/Git/catlog`) forced a
switch of our whole harness to the **NLL objective** (was linear `-E[r]`), a **faithful** IndeCateR, and
**per-epoch eval / best-over-training** so slow convergence is not mistaken for collapse. Under that fair
protocol the collapse disappears.

**Fair baseline table (NLL, lr 0.001, 25 epochs, best-over-training escape@0.7 / best balanced-acc, 10 seeds):**

beta = 0.01 anneal (entropy stabilizer ON for all samplers):
| config | rloo | indecater | orbit |
|---|---|---|---|
| all four (hasrep/ge3 x V8/V10) | 100% | 100% | 100% |
Everyone escapes; differences are only convergence speed (orbit fastest).

beta = 0 (NO stabilizer, isolates the estimator; also faithful IndeCateR, which uses no stabilizer):
| config | rloo | indecater | orbit |
|---|---|---|---|
| hasrep V=8   | 100% / 0.990 | 100% / 0.989 | 100% / 0.990 |
| hasrep V=10  | 90% / 0.935  | 100% / 0.973 | 100% / 0.980 |
| ge3distinct V=8  | 100% / 0.884 | 100% / 0.884 | 100% / 0.888 |
| ge3distinct V=10 | 100% / 0.861 | 100% / 0.859 | 100% / 0.856 |

**Verdict:** No collapse in the fair regime (worst is vanilla 90% at the single hardest config). Orbit's
accuracy edge is marginal and localized (only hasrep V=10: orbit 0.98 > indecater 0.97 > rloo 0.935);
on ge3distinct all three are identical (orbit even marginally lowest at V=10). So C1 (collapse),
C3 (orbit rescues), C4 (orbit uniquely necessary) DO NOT survive. What survives: orbit converges fastest
(plateau by epoch ~1-3 vs ~25 for vanilla) and a marginal reliability edge at the hardest config.

Confounds that produced the earlier "collapse": (a) short epoch budget (6) + fast beta-anneal;
(b) linear `-E[r]` objective; (c) final-epoch metric. All three fixed now.

## The theory that survives: both are Rao-Blackwell, differing in what they condition on
REINFORCE gradient `g(w)=r(w) grad log q(w)`, `w~q`; RB replaces `g` by `E[g|T(w)]`.
- **IndeCateR** conditions on `w_{-i}` and marginalizes each concept i exactly over its V categories
  (removes per-concept sampling variance). Cost: **n*V*K reward (program phi) evaluations / step**.
- **Ours (orbit)** conditions on the orbit-class under the reward's symmetry group and marginalizes the
  within-orbit position (removes the symmetry-induced within-orbit variance). Because the reward is
  G-INVARIANT (constant on the orbit), it needs only **K reward evals / step** (+ K*M cheap score evals).

They overlap on value-relabeling tasks (relabeling one digit is partly per-dimension), which is why
accuracy is near-identical at V<=10. The genuine differentiator is COMPUTE: orbit is independent of V in
reward-evals; IndeCateR grows as n*V. Invisible at V<=10; decisive at large V / expensive phi, where
IndeCateR's n*V*K and exact WMC (DeepProbLog) both blow up but orbit stays flat.

## Reframed contribution (to test, not yet claimed)
Orbit-averaging is a symmetry-exploiting Rao-Blackwell score estimator that matches per-dimension RB
(IndeCateR) on accuracy while scaling far better in reward-evaluations, so it is the estimator to use
when the concept space is large or the program is expensive. Demonstrate at LARGE V (and/or expensive
phi): accuracy comparable, wall-clock / reward-evals far lower; exact inference intractable there.

## Next steps
1. Large-V scale experiment: accuracy AND wall-clock/reward-evals vs V for rloo/indecater/orbit; exact as
   the intractability marker. Needs concepts beyond MNIST-10 (synthetic, or repeated-MNIST with V>10 via
   a larger label space) OR a task where phi is expensive.
2. ibex Slurm array (add --seed flag; one (V, method, seed) per job) so the V-sweep runs in parallel.
3. Keep per-epoch eval logs on every run (training evolution, catch failures).
