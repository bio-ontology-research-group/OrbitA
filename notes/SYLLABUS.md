# Syllabus — background to master for the orbit-averaged-NeSy paper (AAAI-27)

*A learning path, not a citation list. Companion to `paper/READING.md` (which is the "papers we
cite, ordered by leverage" list). This file adds the **prerequisite concepts** and the background
sources that actually teach them — the machinery `paper/READING.md` assumes you already own.*

The paper is one sentence in this vocabulary: **orbit-averaging the REINFORCE score over the
reward's symmetry group `G` is a Rao–Blackwellization that fixes the reasoning-shortcut collapse in
sampling NeSy.** Each module below is one noun in that sentence.

## Dependency spine (read in this order)

score-function estimator → baselines/RLOO → Rao–Blackwell → group actions & orbits → NeSy
likelihood/WMC → sampling NeSy (NeSyDM) → reasoning shortcuts → RB-of-gradients lineage → theory
legs (gradient semiring, lifted inference).

## Time-boxed critical path (reviewer-pressure order)

Module 0/1 (RLOO + Chen–Dobriban) → Module 4 (NeSyDM) → Module 5 (Marconato RS) → Module 6
(Orbit-Diffusion). The estimator, the theory, the rival, the problem, the closest competitor — the
five that decide acceptance. Everything else is context you can gist.

---

## Module 0 — The estimator you build on  🟢 (REINFORCE + RLOO reconstructed by FZ, incl. the collapse intuition; formalization via RB is Module 1)

*Session 2026-07-05: FZ reconstructed, Socratically, the whole chain — why we differentiate the
action's log-probability and never the reward (black-box value at a discrete draw, no formula/slope);
the update = score × reward; baseline & advantage; unbiasedness (baseline must be independent of the
sampled action); why the true average is intractable (exponential action space) → the batch-mean
baseline → RLOO's leave-one-out fix; and the collapse (C2): on an orbit the reward is flat → advantage
≈ 0 → no signal about which concept assignment is right. Still to do: the sharper "direction failure /
orthogonal-to-true-gradient" form is measured, not yet derived; that formalization is Module 1 (RB).*


**Master:** the score-function/REINFORCE estimator; you never differentiate the reward; baselines
leave the estimate unbiased but cut variance; the leave-one-out baseline (RLOO).

- REINFORCE — done. Paper trail if wanted: Williams 1992, "Simple statistical gradient-following
  algorithms"; Sutton & Barto 2nd ed., Ch. 13 (policy gradient).
- **RLOO** — Kool, van Hoof, Welling 2019 (`kool_rloo`). *Defend:* the leave-one-out baseline — with
  K samples, each sample's baseline is the mean of the *other* K−1. This is the estimator
  `method/groupavg_rloo.py` starts from.

## Module 1 — Why averaging helps: Rao–Blackwell

**Master:** the Rao–Blackwell theorem (conditioning on a sufficient statistic never increases
variance); its transfer to gradients under symmetry.

- Classical RB — any math-stat text (Casella & Berger, RB theorem). Only the "conditioning cannot
  hurt, usually strictly helps" statement.
- **Chen, Dobriban, Lee 2020, "invariance reduces variance"** (`chendobriban`) — **theoretical spine
  of the paper.** *Defend:* orbit-averaging a gradient = RB w.r.t. the group; unbiased; **variance
  reduction grows with group size** — the theorem that *predicts the |G|-scaling figure*. Go deep;
  reviewers press hardest here.

## Module 2 — The group machinery

**Master:** group action, orbit, stabilizer, orbit–stabilizer relation (orbit size × stabilizer size
= |G|), group averaging (Reynolds/orbit average = projection onto the invariant subspace).

- A short group-actions primer (Dummit & Foote Ch. 4, or any orbit–stabilizer note). *Defend:* why
  "reasoning shortcut" ⇔ "reward is constant on an orbit," why |G| = V! in has-a-repeat, and the
  groupoid cardinality sum 1/|stabilizer| that `rs_mixed.py` computes.
- Optional HoTT bridge: Baez–Dolan groupoid cardinality (only if keeping the type-theoretic framing
  for the theory legs).

## Module 3 — The NeSy setting

**Master:** the NeSy likelihood as a weighted model count (WMC); exact vs. sampling inference; the
concept-independence assumption and why it's the fault line.

- **DeepProbLog** — Manhaeve et al. (`deepproblog`). *Defend:* exact WMC via knowledge compilation =
  correctness ceiling; why it doesn't scale; assumes concept independence.
- **A-NeSI** — van Krieken et al. (`anesi`). Gist: scalable approximate inference; a sampling baseline.
- (`notes/LIFTED_WMC_RESULT.md` sits here — the exact-WMC-beats-sampling foundation.)

## Module 4 — The rival: NeSyDM  (deepest read)

**Master:** masked/discrete diffusion over concepts; the RLOO-with-1/WMC objective; their "concept
dependency" claim.

- **NeSyDM** — van Krieken et al. 2025 (`nesydm`). *Defend:* exactly *why* it collapses on
  symmetric-reward tasks and *why the graft didn't transfer* (Phase-3 open question). The deepest
  read of the twelve — a reviewer assumes you matched it apples-to-apples.

## Module 5 — The problem: reasoning shortcuts

**Master:** RS as unintended optima; the conditions that cause them; how they're counted.

- **Marconato et al. 2023, RS analysis** (`marconato_rs`) — *the definition of the whole problem.* Deep.
- **RSBench + countrss** — Bortolotti et al. (`rsbench`). *Defend:* how `countrss` counts RS
  solutions — *defines the x-axis* (|G|) — and why **MNLogic fits (symmetric CNF → S_V) but MNAdd
  does not** (sum needs a sum-preserving group). External-validity home.
- **BEARS** — Marconato et al. (`bears`). Gist: ensemble *calibration* over RS — a *different axis*
  (confidence, not learning reliability). Needed to say clearly what you are *not* doing.

## Module 6 — The novelty differential (RB-of-gradients neighbors)

**Master:** who else Rao–Blackwellizes a gradient under symmetry, and the one-sentence difference.

- **Orbit-Diffusion** — Tong et al. 2025 (`orbitdiff`) — closest neighbor. *Defend:* they RB the
  **MSE/regression** gradient under **data** symmetry; you RB the **score/REINFORCE** gradient under
  **reward** symmetry. Read deep enough to say that in one breath.
- **Liu et al. 2019, RB for discrete distributions** (`liu_rb`) — closest RB-REINFORCE lineage;
  condition on a sufficient statistic of the *distribution*, not a reward symmetry.
- **IndeCateR** — De Smet et al. (`indecater`) — variance reduction via local marginalization, *not
  symmetry*; an estimator baseline.
- **MDP homomorphic networks** — van der Pol et al. (`mdphom`) — symmetry via equivariant
  *architecture*, not the estimator; nearest RL-symmetry neighbor.

## Module 7 — The theory legs (only if scope includes TODO 2/3)

**Master:** the gradient semiring; lifted inference.

- Gradient semiring — Eisner 2002 (parameter estimation over semirings) + aProbLog (Kimmig et al.);
  the "value and its gradient in one pass" reading in `LEARNING_PLAN.md` TODO 2.
- Lifted inference — van den Broeck 2011 (PDF: `vandenbroeck2011_lifted_foknowledge_compilation`);
  exploits Aut(T) to beat |G| forward passes — the wall TODO 3 wants to dissolve.
