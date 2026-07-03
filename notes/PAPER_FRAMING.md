# Paper framing — orbit-averaged gradients for symmetric NeSy learning

*Framing doc (not prose). Started 2026-07-03. Seeds the paper; transfers into `paper/` once scope +
external-validity result are locked. Companion: ORBIT_RLOO.md (results), grounded-research rule =
translate-don't-generate, read each cited paper in full, verify every identifier.*

## Working titles (pick later)
- *Reasoning shortcuts are symmetries: orbit-averaged gradients for reliable neuro-symbolic learning*
- *Fixing the diffuse-reward collapse in sampling-based neuro-symbolic learning*

## One-paragraph pitch
Sampling-based neuro-symbolic (NeSy) learners estimate the label likelihood's gradient with a
REINFORCE/RLOO score. On tasks whose label is invariant under a symmetry group `G` (reasoning
shortcuts: many concept assignments satisfy the label), that reward is *diffuse*, the sampled
gradient **misdirects**, and training **collapses** — a learning-reliability failure that current
methods (including SOTA NeSyDM) neither fix nor measure. We show the collapse-rate grows with the
symmetry-group size, that it is a gradient-*direction* problem, and that **averaging the score over
`G`** (a Rao-Blackwellization with respect to *reward* invariance) restores the direction and yields
reliable learning.

## Contributions (claims)
- **C1 (characterization + metric).** Sampling-based NeSy exhibits a *bistable collapse* on
  symmetric-reward tasks, and **collapse-rate grows with symmetry-group size `|G|`**. This
  learning-reliability axis is unmeasured in prior NeSy/RS work.
- **C2 (mechanism).** The collapse is a **gradient-direction** failure — the sampled score is nearly
  orthogonal to the exact gradient early in training — *not* merely high variance.
- **C3 (method + necessity).** **Orbit-averaging the score over the reward's symmetry group `G`**
  restores alignment and, with light entropy stabilization, gives **reliable escape across the whole
  `|G|` range**; ablation shows orbit-averaging is **necessary** (orbit-only and entropy-only each
  ~50%; combined 100%).
- **C4 (aspirational, Stage 2 / scope-dependent).** Combined with a joint (concept-dependent)
  perception, orbit-averaging improves over NeSyDM on [reliability / accuracy on high-symmetry tasks
  / calibration]. — PENDING (needs Phase-3 NeSyDM ablation + Stage-2 experiment).

## Claim → evidence map
| claim | evidence (have) | gap |
|---|---|---|
| C1 | V-sweep: vanilla escape 10→9→7 as V:6→8→10 (`|G|=V!`); per-seed bimodal (0.49 or 0.9+); NeSyDM 0.50 on has-a-repeat (verified) | external benchmark (RSBench/MNLogic); 2-D V×n to dramatize |
| C2 | cosine-to-exact-gradient: vanilla 0.11 vs orbit 0.99 at epoch 1; grad_std comparable (so not variance) | tie to formal theorem |
| C3 | orbit+β0.01 → 10/10 across V∈{4..10}, n=4; ablation orbit-only 4/7/5, entropy-only 7/5/4, both 10/10/10 | finite-M theorem; larger n/V |
| C4 | — | Phase 3 (why graft didn't transfer) → Stage 2 (joint perception) |

## Section outline (AAAI-27)
1. Intro — RS-as-symmetry; the unmeasured reliability failure; our fix.
2. Background — NeSy likelihood + RLOO score; reasoning shortcuts as reward symmetries.
3. The collapse phenomenon — characterization + collapse-rate metric + `|G|` dependence (C1).
4. Method — orbit-averaged score = RB over reward invariance (C3); relation to entropy stabilizer.
5. Theory — alignment / projection-onto-`G`-invariants; RB variance; finite-M (C2).
6. Experiments — controlled V×n; external RSBench; ablation; (Stage 2 if in scope).
7. Related work — see below.
8. Conclusion + limitations (known `G`; product perception; scope of tasks).

## Gaps blocking submission
- **External-validity experiment** on an established benchmark (RSBench **MNLogic** with symmetric
  formulas is the best `S_V`-compatible fit; MNAdd is NOT — sum needs a different group).
- **Formal alignment theorem** finished (finite-M bias bound).
- **Scope decision:** analysis/method paper (C1–C3, ready-ish) vs beat-NeSyDM (needs C4 → Phase 3 +
  Stage 2).

---

## Related work (grounded — verification status marked; full read REQUIRED before final cite)

**Citation policy (per FZ, grounded-research):** cite the **PUBLISHED version** and build BibTeX from
its **resolving DOI via doi2bib** — *not* the arXiv preprint. Rely on arXiv **only** when a paper has
no published version. **All references below are published** (NeurIPS/UAI/ICML/ICLR), so each needs a
published-DOI BibTeX (doi2bib; DBLP/proceedings as fallback if no DOI). The arXiv IDs here are
verified *pointers* (title-matched 2026-07-03) for reading + lookup, not the citation of record.

Status legend: [READ]=read in full/close-read here; [ABS]=abstract/differential confirmed here;
[SRCH]=from lit-search summaries, **must full-read before citing**. arXiv IDs title-verified.

### Neuro-symbolic learning + gradient estimators
- **DeepProbLog** — Manhaeve et al., NeurIPS 2018, arXiv 1805.10872. [SRCH] Exact WMC via knowledge
  compilation; our exact-inference reference/ceiling; does not scale, assumes concept independence.
- **A-NeSI** — van Krieken et al., NeurIPS 2023, arXiv 2212.12393. [SRCH] Approximate neural
  inference for scalable NeSy; a sampling/approx baseline.
- **NeSyDM (Neurosymbolic Diffusion Models)** — van Krieken et al., NeurIPS 2025, arXiv 2505.13138.
  [READ, working] SOTA; discrete diffusion models concept *dependence*; RLOO-style score; **no
  symmetry in the gradient**. Our primary rival; 10-seed protocol → apples-to-apples.
- **IndeCateR / CatLog-derivative** — De Smet et al., NeurIPS 2023, arXiv 2311.12569. [SRCH]
  Lower-variance-than-REINFORCE for products of independent categoricals via exact local
  marginalization — **variance reduction, not symmetry**. Key estimator baseline.

### Reasoning shortcuts
- **Reasoning-shortcut analysis** — Marconato et al., NeurIPS 2023, arXiv 2305.19951. [SRCH] RS =
  unintended optima; 4 conditions; mitigations (concept sup., reconstruction, multitask). Framing.
- **BEARS** — Marconato et al., UAI 2024, arXiv 2402.12240. [SRCH] Ensemble *calibration* over RS
  (concept-level confidence). RS-aware baseline; addresses calibration, not learning reliability.
- **RSBench** — Bortolotti et al., NeurIPS 2024 D&B, arXiv 2406.10368. [SRCH] Benchmark suite;
  **`countrss`** formally counts RS solutions = quantifies `|G|` per task. Our external-validity home;
  x-axis for the collapse-rate figure.

### Rao-Blackwellized / variance-reduced score estimators
- **Rao-Blackwellized stochastic gradients for discrete distributions** — Liu et al., ICML 2019,
  arXiv 1810.04777. [SRCH] RB of REINFORCE by conditioning on a sufficient statistic of the
  *distribution* — **not reward symmetry**. Closest RB-REINFORCE lineage.
- **RLOO ("Buy 4 REINFORCE samples…")** — Kool et al., ICLR 2019 (workshop). [SRCH] Leave-one-out
  baseline; the estimator we build on.

### Orbit-averaging = Rao-Blackwellization (the two collisions — CLEARED)
- **A group-theoretic framework for data augmentation ("invariance reduces variance")** —
  Chen, Dobriban, Lee, NeurIPS 2020, arXiv 1907.10905. [READ, full-text] Orbit-averaging the
  **ERM/supervised** gradient under **data-distribution** symmetry = RB; **variance reduction ∝ group
  size, unbiased**. REINFORCE/reward/discrete/NeSy = absent. → We **cite as our theoretical
  foundation**; it *predicts* our `|G|`-scaling figure.
- **Rao-Blackwellised gradient estimators for equivariant denoising diffusion (Orbit Diffusion)** —
  Tong et al. (incl. Van den Broeck, Niepert), NeurIPS 2025, arXiv 2502.09890. [READ, full-text] RB
  of the **MSE denoising (regression)** gradient under **data** symmetry (SE(3)/atom perms).
  REINFORCE/reward/discrete/NeSy = absent. Closest neighbor → **differential required**.

### Symmetry in RL / policy gradients
- **MDP homomorphic networks** — van der Pol et al., NeurIPS 2020, arXiv 2006.16908. [SRCH]
  Equivariant policy/value *architectures*; symmetry of the *MDP state-action*, not the estimator or
  a reward-relabeling group. Nearest RL-symmetry neighbor.

### The novelty differential (the paragraph a reviewer needs)
Orbit-averaging a gradient as Rao-Blackwellization is established for **supervised/regression losses
under *data* symmetry** (Chen–Dobriban 2020; Orbit-Diffusion 2025). We transfer it to a distinct
quadrant: the **score-function/REINFORCE estimator** (discrete latents, high variance) under
**reward/constraint invariance**, in **neuro-symbolic reasoning-shortcut** learning — none of the
prior work touches score-function estimators, reward-invariance, discrete latents, or NeSy. Our
added empirical axis (learning reliability / collapse-rate vs `|G|`) is unmeasured by the RS
literature (Marconato 2023, BEARS 2024, RSBench 2024), which report concept quality / calibration.

**TODO before final citation:** (1) full-read every [SRCH] paper (grounded-research rule); (2) for
each, get the **published-version BibTeX via doi2bib** (resolving DOI); DBLP/proceedings if no DOI;
arXiv only for unpublished; (3) run `check_all.py` / `check_dois.py` on the resulting `.bib` and treat
any FAIL as blocking; (4) add exact venue/pages.
