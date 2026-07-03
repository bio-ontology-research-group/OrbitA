# Paper proposals (recorded 2026-07-01)

Two mutually-compatible proposals. Proposal 1 is the achievable AAAI-27 submission;
Proposal 2 is the higher-ceiling follow-on. Companion evidence: LIFTED_WMC_RESULT.md.

---

## Proposal 1 — Part-A-centered (target: AAAI-27)

**Working title:** *Reasoning shortcuts are symmetries: when sampling-based neuro-symbolic
learning fails.*

**Contribution type:** ANALYSIS / CHARACTERIZATION. NOT a new method.

**Core claim:** The symmetry group of a NeSy task's symbolic program (its reasoning-shortcut
structure) predicts whether sampling-based NeSy (NeSyDM, the SOTA) can learn it. When the
symmetry makes the constraint's satisfying set *diffuse*, the sampled (RLOO) gradient is
uninformative and NeSyDM fails (chance accuracy, diverging loss); exact WMC learns it. There
is a hard learnability boundary (XOR/parity is unlearnable by any method, exact or sampled).

**Evidence we already have (verified):**
- Real NeSyDM fails has-a-repeat (label-acc 0.50, loss diverges) vs exact WMC 0.96; ruled out
  bug (sum control 0.96), sample budget (loss_S=1024), slowness (30 epochs), eval fairness.
- sum-of-n: exact learns (concept 0.78-0.98) and scales; naive ground WMC infeasible n>=8.
- parity: unlearnable by ALL (loss-landscape boundary, not estimation).
- DeepProbLog (classical exact WMC) ~ties our exact circuit -> confirms the fix is *exact
  inference*, not our specific circuit.

**Story arc:** reasoning shortcuts (Marconato et al.) -> reframe as symmetries (homotopy-
cardinality lens) -> the symmetry determines whether the sampling reward is informative or
diffuse -> the SOTA (NeSyDM) fails exactly where the symmetry is diffuse -> exact WMC fixes it
-> the XOR boundary shows exactness fixes gradient noise, not a flat landscape.

**Honest strengths:** a rigorously verified failure of a 2025 SOTA method; a clean predictive
criterion (symmetry -> learnability); the unifying symmetry framing.

**Honest weaknesses:** NOT a methods advance -- exact WMC is classical (DeepProbLog), which
ties us. The ingredients (reasoning shortcuts, RL credit-assignment, exact WMC) are each
individually known. The homotopy/HoTT layer is organizing *language*, not a distinct empirical
lever (plain group symmetry suffices). Novelty for AAAI is therefore BORDERLINE and rests
entirely on the characterization being seen as a new, useful insight.

---

## Proposal 2 — Part B project (longer horizon, higher ceiling)

**Working title:** *Differentiable lifted weighted model counting for scalable exact
neuro-symbolic learning.*

**Contribution type:** METHODS -- the genuine advance.

**Core claim:** A differentiable lifted WMC circuit computes exact NeSy inference in polynomial
time on domain-liftable relational theories where propositional exact (SDD / DeepProbLog) is
exponential and sampling (NeSyDM) fails to learn -- reconciling exactness with scale.

**What it needs:**
1. A domain-liftable relational task with latent *binary* relations where the SDD is provably
   exponential but the WFOMC is polynomial. This is the hard part: the "Step-1 dichotomy" --
   factorizable theories give poly SDD (no gap); non-liftable theories (transitivity) give exp
   on both sides (no gap); the exp-SDD-and-poly-lifted sweet spot is the subtle FO²
   domain-liftability regime, not an off-the-shelf example.
2. A differentiable lifted WFOMC engine. Forclift (the reference lifted counter) is Scala and
   NOT differentiable; building a differentiable one is itself a contribution. Alternative: a
   hand-coded differentiable closed-form for ONE specific liftable theory (weeks, not months).
3. Baselines: DeepProbLog (expect exponential grounding/SDD blow-up as n grows) and NeSyDM
   (expect learning failure from symmetry).

**Risk:** HIGH. Step 1 is research-level; Step 2 is weeks (one theory) to months (general
engine). NOT a safe bet for the AAAI-27 timeline.

**Relationship to Proposal 1:** Proposal 1's NeSyDM-failure + DeepProbLog-slowness are the
*motivation* for Proposal 2. Ship 1 now; pursue 2 next.
