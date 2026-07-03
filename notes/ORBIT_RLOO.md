# Orbit-aware RLOO: lifting the gradient direction for sampling-based NeSy

*Working notes — started 2026-07-02. Companion to LIFTED_WMC_RESULT.md and PAPER_PROPOSALS.md.
This is the direction that actually looks promising after the count-correction (multiset) turned
out small.*

## One-line thesis
Sampling-based NeSy (NeSyDM's RLOO) fails on symmetric / diffuse-reward tasks not because its
gradient is too *noisy* but because it points the *wrong way*: it reinforces the specific sampled
concept values, which the label cannot identify. **Averaging the REINFORCE score over the
label's symmetry group `G` removes that misdirected component and aligns the sampled gradient
with the exact one — letting the sampler learn tasks it otherwise cannot.**

## Motivation (the story arc)
1. Reasoning shortcuts = elements of an **orbit** (the confusion set of label-consistent worlds).
2. NeSyDM approximates the WMC by **sampling** (RLOO); on large-symmetry tasks (has-a-repeat,
   `S_10` value-relabeling) the reward is **diffuse** — satisfied by any relabeling — so a single
   sample reinforces arbitrary specific digits. NeSyDM fails here (0.50; verified, LIFTED_WMC_RESULT).
3. Exact WMC learns it (0.96) — but doesn't scale. We want the **scalability of sampling** with the
   **correctness of exact** on these symmetric tasks.
4. Fix: make the sampler **orbit-aware** — average its score over `G` so it reinforces the
   *coincidence structure* (the partition the label determines), not the accidental values.

## The method: orbit-averaged RLOO
Vanilla RLOO per sampled world `w`: gradient term = `(r(w) − b) · ∇log q(w)`, where `r` is the
label-match reward and `b` the leave-one-out baseline.

Orbit-averaged RLOO: replace `∇log q(w)` with a **q-weighted average of `∇log q(σ·w)` over M
sampled relabelings `σ ∈ G`** (softmax over `log q(σw)`, identity anchored). Reward unchanged
(`r` is `G`-invariant). Concretely for has-a-repeat: sample `(3,3,5)` → also form `(7,7,2),(1,1,9),…`
→ average their scores → the gradient reinforces "slots 1,2 coincide", not "both are 3".

## Contribution (what's new)
- A **drop-in modification to the NeSy *sampler*** that fixes the diffuse-reward failure — "lifting
  the gradient direction", not the count. Distinct from and complementary to exact lifted WMC.
- Requires only the **constraint's symmetry group `G`** (the automorphisms of the logic program —
  the same info lifted inference uses; sample from `G` if large). Inert when `G` is trivial
  (informative reward, e.g. sum), so it *targets exactly NeSyDM's failure regime*.
- **Positioning in HoTT terms:** this is the **homotopy** side (group action / orbits), NOT the
  type-theory side (Σ-type counting). It is a *second, distinct* homotopy lever, separate from the
  `|Aut|` count correction (which was empirically small). Orbit-awareness here = **gradient
  alignment**. Type theory still carries no empirical weight — consistent with all prior findings.

## Results so far (RLOO stand-in, NOT real NeSyDM yet — see caveats)
`method/groupavg_rloo.py`: one CNN, three estimators (exact / vanilla RLOO / orbit RLOO), has-a-repeat.

| task | exact | vanilla RLOO | orbit RLOO |
|---|---|---|---|
| n=3 (majority 0.72) | 0.982 | 0.877 | **0.963** (≈ exact) |
| n=4 (majority 0.51) | 0.971 | 0.712 | **0.854** (partial) |

acc = label accuracy. Orbit-RLOO beats vanilla at both n; fully rescues n=3, partially n=4.

## Mechanism (verified — it is DIRECTION, not variance)
Gradient-alignment diagnostic = cosine of each estimator's gradient to the *exact same-objective*
gradient. Early epochs (n=3, seed0), where learning is decided:

| epoch | vanilla `cos_draw` | orbit `cos_draw` |
|---|---|---|
| 0 | 0.11 (≈orthogonal) | 0.43 |
| 1 | 0.13 | **0.99** |
| 2+ | 0.99 | 0.99 |

- Vanilla's early gradient is nearly orthogonal to exact → it flails in the diffuse reward.
- Orbit's snaps into alignment by epoch 1.
- `grad_std` (noise magnitude) is **comparable** between them → **not** a variance effect.
- At n=4 vanilla's gradient literally **collapses** (cos=0, grad=0, reward goes constant → dead
  advantage); orbit keeps a live, aligned gradient.

**So the Rao-Blackwell / variance-reduction framing is the WRONG explanation. The right one is
projection onto the `G`-invariant subspace → improved gradient direction.**

## Theory: the alignment theorem (draft 2026-07-02)

**Setup.** Perceptor `q_θ(w|x)` factorized over positions. Group `G` acts on worlds (for
has-a-repeat: `S_V` value-relabeling). Reward `r` is `G`-invariant: `r(σ·w) = r(w)`. Objective
`J(θ) = E_{w~q}[r(w)]` (= the label WMC; what RLOO maximizes). Vanilla one-sample estimator
`g(w) = (r(w) − b)·∇log q(w)`. Orbit estimator `ḡ(w) = (r(w) − b)·s̄(w)`, where
`s̄(w) = E_{σ~π(·|w)}[∇log q(σ·w)]` and `π(σ|w) ∝ q(σ·w)` (the q-weighted orbit distribution).

**Key operator.** Let `T(w)` = the orbit of `w`. The map `s̄ = E[∇log q | T]` is the **conditional
expectation given the orbit** = the **orthogonal projection in L²(q) onto orbit-constant
(G-invariant) functions**. Call it `P`. So `s̄(w) = (P ∇log q)(w)`.

**Claim 1 (unbiased, full orbit).** `E_w[ḡ] = ∇J`.
*Proof.* `r − b` is orbit-constant, so `E[(r−b)·h] = E[(r−b)·Ph]` (tower rule / self-adjointness of
`P`). Take `h = ∇log q`: `E[ḡ] = E[(r−b)·P∇log q] = E[(r−b)·∇log q] = ∇J`. ∎ (ḡ is literally the
Rao–Blackwellization of `g` conditioned on the orbit statistic `T`.)

**Claim 2 (variance, full orbit).** `Var(ḡ) ≤ Var(g)` — Rao–Blackwell. *But this is the limit
claim; our finite-M self-normalized estimator does NOT realize it (see caveat), which is why the
measured `grad_std` was not lower.*

**Claim 3 (alignment — the empirically relevant one).** Decompose the score:
`∇log q = P∇log q + (I−P)∇log q = s̄ + e`, where `e` is the **off-orbit component**, `E[e]=0` and
`e ⊥ (orbit-constant functions)` in L²(q). Then `g = ḡ + (r−b)·e`. The extra term `(r−b)·e` has
**zero mean and is orthogonal to `∇J`** (since `∇J` lies in the span reachable by orbit-constant
weighting). So per finite sample, vanilla `g` = signal (`ḡ`, aligned with `∇J`) **plus orthogonal
contamination** `(r−b)e`; orbit-averaging removes exactly that contamination. Hence expected
directional alignment improves: `E[cos(ḡ, ∇J)] ≥ E[cos(g, ∇J)]`.

**Why the effect is concentrated EARLY (matches the data).** `‖e‖` is large exactly when `q` is
spread across the orbit — i.e. early training / diffuse reward, where samples scatter over many
relabelings. As `q` concentrates, `e → 0` and both estimators align. This predicts the observed
`cos_draw`: vanilla ≈0.11 → 0.99 only after a couple epochs; orbit ≈0.99 by epoch 1.

**Finite-M caveat (must be in the theorem).** We estimate `s̄` with `M` sampled relabelings and
**self-normalized** importance weights `softmax(log q(σw))` → **biased at finite M**, bias `O(1/M)`,
with its own MC variance (this is likely why `grad_std` didn't drop and why n=4 is only partially
rescued). The theorem should: (i) state Claims 1–3 in the `M→∞` / exact-weight limit, (ii) bound
the finite-M bias and give an M–accuracy tradeoff, (iii) note identity-anchoring keeps `M=1`
equal to vanilla.

**Status:** Claims 1 and the projection structure are solid; Claim 3's alignment inequality needs
the precise inner-product/normalization argument (cosine is not linear, so "≥" needs care — likely
via `E[⟨g,∇J⟩]=E[⟨ḡ,∇J⟩]=‖∇J‖²` with `Var` reducing the normalizer's inflation). Finite-M bounds
are the main open work.

## Honest caveats (do not overclaim)
- Experiments so far use a **minimal RLOO stand-in, not real NeSyDM** (no diffusion/DiT/entropy).
  "Beats NeSyDM" is NOT yet shown — needs real NeSyDM baseline + graft.
- **Partial at n=4**: real residual gap to exact; unknown if finite-M or fundamental.
- Requires **known `G`**. Unknown/learned symmetry is a harder, weaker-guarantee regime.

## Experiment plan
1. **M-scaling at n=4** (M=32,64): is the n=4 gap finite-M or fundamental? [running]
2. **Scale n=5,6**: does orbit's advantage over vanilla grow with orbit size? [running]
3. **Real NeSyDM**: baseline on these tasks (have: 0.72@n3, 0.50@n4), then **graft orbit-averaging
   into simple_nesy_diff.py's RLOO score**. This is what earns the "beats NeSyDM at scale" claim.
4. **Formal alignment theorem** (projection onto `G`-invariants).

## Stage 1 result: collapse-rate vs symmetry-size (2026-07-03)

`groupavg_rloo.py` now parameterizes the value support **V** (`|G|=V!` = symmetry-size knob).
has-a-repeat, n=4, β=0.01 fixed for BOTH estimators (isolates the orbit contribution), 10 seeds:

| V (|G|) | 4 (24) | 5 (120) | 6 (720) | 7 (5k) | 8 (40k) | 10 (3.6M) |
|---|---|---|---|---|---|---|
| vanilla escape/10 | 10 | 10 | 10 | 10 | **9** | **7** |
| orbit escape/10   | 10 | 10 | 10 | 10 | **10** | **10** |

**The clean thesis figure:** vanilla's reliability degrades monotonically as `|G|` grows; orbit stays
flat at 10/10. Divergence is in the large-symmetry / diffuse-reward regime — exactly where the
mechanism should bite. Claim: *orbit-averaging's benefit grows with symmetry-group size — negligible
when small, decisive when large.* (Gap widens further at higher n: vanilla β=0.01 was 5/10 @ n5,
4/10 @ n6 — so a 2-D V×n sweep makes it more dramatic.) This is the RSBench-`countrss` story on the
pure symmetry-size axis. MNAdd deliberately NOT used (sum ≠ S_V-invariant; needs a sum-preserving
group — a later generalization).

## Literature review + refined contribution (2026-07-02/03)

### Novelty (2 lit agents + WebFetch on abstracts)
- **RB-over-orbit gradient = Rao-Blackwell is PRIOR ART.** Chen–Dobriban–Lee 2020 "Invariance
  reduces Variance" (arXiv 1907.10905; ERM/data-aug, DATA symmetry) and **Orbit-Diffusion** (Tong,
  …, Van den Broeck, Niepert; NeurIPS 2025, arXiv 2502.09890; diffusion REGRESSION gradient, DATA
  symmetry). Both supervised/regression under DATA symmetry; **neither touches REINFORCE/score,
  reward-invariance, discrete latents, or NeSy** (confirmed at abstract level — full-text read still
  advisable, low risk). Orbit-Diffusion is the closest neighbor (same venue/year, NeSy-adjacent
  authors) → MUST differentiate.
- **Our instantiation appears NOVEL:** averaging the REINFORCE/score estimator over the REWARD's
  symmetry group, in NeSy diffuse-reward/RS tasks. RB-REINFORCE lineage (Liu 2019 1810.04777,
  IndeCateR 2311.12569, RLOO, Titsias) never uses reward symmetry; RL-symmetry (van der Pol MDP
  homomorphic nets 2006.16908, HPG) never averages the score; NeSyDM/A-NeSI never use symmetry for
  the gradient.
- **Differential related-work to write:** "orbit-RB applied to ERM (Chen–Dobriban) / diffusion
  regression (Orbit-Diffusion) under DATA symmetry → we apply it to the SCORE estimator under
  REWARD symmetry, in NeSy."
- **NOVELTY GATE CLEARED (2026-07-03, full-text read of both PDFs via WebFetch):**
  - Orbit-Diffusion (2502.09890): RB of the MSE **denoising/regression** loss under **data** symmetry
    (SE(3)/atom perms). REINFORCE / policy-gradient / reward / discrete latents / NeSy = ALL ABSENT.
    Theorem = RB variance < data-augmented diffusion gradient.
  - Chen–Dobriban (1907.10905): RB of the **ERM/supervised** empirical-risk gradient under
    **data-distribution** invariance. REINFORCE / reward / discrete / NeSy = ALL ABSENT. Result =
    variance reduction ∝ group size, unbiased. → cite as our THEORETICAL FOUNDATION; it predicts our
    Stage-1 "benefit grows with |G|" figure.
  - Verdict: ours is distinct on BOTH axes (score-function estimator + reward-invariance + discrete +
    NeSy). Novelty confirmed at instantiation level; principle credited + extended, not hidden.

### Benchmarks (RSBench is the home)
- **RSBench** (Bortolotti/Marconato et al., NeurIPS 2024 D&B, arXiv 2406.10368). Ships **`countrss`**
  = formally counts reasoning-shortcut solutions per task = **quantifies |symmetry group|**. That's
  our x-axis.
- **Controlled:** MNAdd-EvenOdd, MNAdd-Half (guaranteed RS; from BEARS), **MNLogic** (tunable k /
  CNF → sweep RS-count). NeSyDM runs these with a public **10-seed protocol** → apples-to-apples,
  reuse `HEmile/neurosymbolic-diffusion`.
- **Complex/relational:** Kand-Logic (entangled shape/color) or MNMath (systems of eqns, ~49 RS).
- **THE GAP = our metric:** no method measures **collapse-rate / across-seed reliability**. Key
  figure = **collapse-rate vs `countrss`**. Also report label-acc, concept-acc, ECE.

### Contribution (refined, two angles)
1. **Instantiation:** reward-symmetry RB on the score estimator for NeSy (mechanism credited to
   Chen–Dobriban / Orbit-Diffusion; ours = the reward-symmetry + score + NeSy quadrant).
2. **Metric/framing:** learning-reliability (collapse-rate) vs formal RS-count — unmeasured gap.
Empirical NeSy paper on established benchmarks; does NOT claim the RB principle.

### Refined plan
- **Phase 2 (next):** port orbit-averaged estimator to RSBench (MNAdd-EvenOdd/Half + MNLogic);
  baselines exact / vanilla RLOO / NeSyDM / BEARS; **figure: collapse-rate vs countrss**. Then
  Kand-Logic.
- **Open risk:** NeSyDM graft didn't transfer on has-a-repeat → run orbit-averaging via our CLEAN
  estimator on the ported RSBench tasks (not the graft), or diagnose/fix the graft.
- **Todo:** full-text read of 2502.09890 + 1907.10905 (differential); alignment theorem drafted.

## Files
- `hott-nesy-learning/method/groupavg_rloo.py` — exact/vanilla/orbit RLOO on has-a-repeat, with
  per-epoch logs (loss, grad_std, cos_mean, cos_draw) and per-instance predictions saved.
- Prior: `lifted_hasrepeat.py` (exact), `lifted_vs_rloo.py` (sum).
- `neurosymbolic-diffusion/.../simple_nesy_diff.py` — orbit graft (gated by `self.orbit_M`).
- `neurosymbolic-diffusion/.../mnist_op/orbit_nesydm.py` — real NeSyDM vanilla-vs-orbit runner.

---

## Update 2026-07-02: scaling, NeSyDM diagnosis, reframe, and plan

### New results (stand-in RLOO, has-a-repeat)
| n | exact | vanilla RLOO | orbit RLOO | note |
|---|---|---|---|---|
| 3 | 0.982 | 0.877 | 0.963 | orbit rescues |
| 4 (M=16/32/64) | ~0.97 | 0.71 / 0.72 / 0.50(collapse) | 0.854 / 0.831 / **0.909** | more M helps; vanilla unstable |
| 5 (unbalanced) | 0.96–0.97 | 0.698 = majority | 0.698 = majority | BOTH fail |
| 6 (unbalanced) | 0.986 | 0.845 = majority | 0.845 = majority | BOTH fail |

n=5,6 were **badly imbalanced** (rep-rate 0.70/0.85) → RLOO advantage saturates (reward ≈ const),
a *different* failure than orbit targets → likely an artifact. **Balanced-sampling retest running.**

### Real NeSyDM (grafted, orbit_M=16) — no transfer, diagnosed
| n | vanilla NeSyDM | orbit NeSyDM |
|---|---|---|
| 3 | 0.727 | 0.722 |
| 4 | 0.502 | 0.496 |
- Diagnostic `orbit_ess` = **6.8 → 9.95 of 16** ⇒ orbit-averaging is **ACTIVE**, not collapsed.
  The t-masking/carry-over dilution hypothesis is **FALSE**.
- Real reason: NeSyDM's *vanilla* already underperforms plain RLOO (0.727 vs 0.877) ⇒ its binding
  bottleneck is its **own extra machinery** (diffusion masking, variational sampling, w-denoising
  loss, the 1/WMC RLOO estimator, hard-to-tune loss_S/lr/entropy), NOT score misdirection.

### Reframe (per FZ, 2026-07-02) — this is NOT a negative result
Success criterion is the *fundamental problem*, not "beat NeSyDM". What we have:
**orbit-RLOO (0.96/0.85–0.91) > vanilla RLOO (0.88/0.71) > NeSyDM (0.72/0.50)**.
So: (1) orbit-averaging improves **RLOO** — a standard NeSy estimator — a standalone contribution;
(2) plain CNN+RLOO already beating NeSyDM is a finding about **NeSyDM's components**, not about us.
The no-transfer likely reflects **architectural/tuning issues in NeSyDM's extras**, to be shown by
ablation.

### Research plan
**Framing:** when a task's label has a symmetry group `G` (diffuse reward / orbit-structured
confusion set), can a *sampling-based* NeSy estimator be made to learn it? Orbit-averaging projects
the score onto `G`-invariants → aligns the gradient. NeSyDM = one failing comparison point.

- **Phase 1 — is the contribution real & scalable? (stand-in)** DONE. It's not a scaling law, it's
  **bistable collapse-vs-learn**; the right metric is **P(escape collapse)**. Over 10 seeds × {n=4,5,6}
  balanced: **orbit 16/30 (53%) vs vanilla 7/30 (23%)** escape (z≈2.5, p≈0.01) — orbit ~doubles the
  escape rate; and learned orbit runs are *better calibrated* (n=6 ECE 0.11→0.03). BUT probabilistic
  (~half still collapse) and noisy per-n (n=4: 4/10 vs 4/10, gain only in quality). Underlying disease
  = RLOO bistability. Per-outcome: collapsed ≈0.49 acc / ECE ~0.51 (confidently wrong); learned
  0.88–0.97 / low ECE.
- **Phase 1b — attack the collapse.** Entropy bonus added to the RLOO loss.
  - **Fixed β sweep (10 seeds):** β=0.03 nearly fixes orbit at n=4 (4→8/10) and n=5 (7→9/10) and
    improves calibration — BUT *kills* n=6 (5→0/10), and β≥0.1 kills all n (policy too soft to
    converge). Entropy helps ORBIT specifically (makes vanilla worse). The useful-β window shrinks
    with n → a fixed β is not robust.
  - **β-annealing (β_start→0 linear) DONE — NEGATIVE.** β_start ∈ {0.1,0.3}: worse than fixed 0.03
    everywhere (n4 1/10, n5 0-1/10, n6 0/10), even below β=0 at n6. Starting β high drops the policy
    into the too-soft regime during the critical early epochs → never gets traction. Annealing from a
    HIGH start is the wrong move.
  - **Current best: fixed β=0.03** (n4 8/10, n5 9/10 — near-reliable) but kills n6 (0/10). Clear
    signal: **the useful β shrinks with n** (n6 needs less). **Small-β sweep {0.01, 0.02} × n4,5,6
    [running, both GPUs]** to test if smaller β fixes n6 while keeping n4,5.
  - **RESOLVED: fixed β=0.01 → 10/10 escape at n=4,5,6 (30/30 seeds), acc 0.89–0.97.** The earlier
    failures were β too high (0.03 kills n6); β=0.01 is a gentle constant that widens the useful
    window to cover all n. Robust escape achieved — no annealing / orbit-entropy needed after all.
    (β=0.02: n4,n5 10/10 but n6 7/10 — 0.01 is the safe setting.)
  - **CRUCIAL control [running]:** does β=0.01 fix *vanilla* rloo too (is orbit necessary?), and does
    orbit β=0.01 hold at n=7,8 (scaling)? If vanilla+β=0.01 also →10/10, entropy is the hero not orbit;
    if vanilla still collapses, **orbit + small-β is the winning combination** and orbit is necessary.
- **Phase 2 — baselines (the fundamental comparison).** On has-a-repeat + a 2nd symmetric task,
  compare estimators: exact WMC (ref), vanilla RLOO, **orbit-RLOO (ours)**, Gumbel-softmax /
  straight-through, NeSyDM. Show orbit-RLOO learns diffuse-reward symmetric tasks where the others
  fail/underperform. Add a 2nd group (e.g. position `S_n`, or exactly-k-distinct) for generality.
- **Phase 3 — NeSyDM ablation & tuning.** Why NeSyDM < plain RLOO: ablate {1/WMC vs plain
  REINFORCE, w-denoising on/off, diffusion on/off}; tune {loss_S, lr, entropy_weight} (FZ: NeSyDM
  is hard to tune). Then test orbit-averaging on the tuned/ablated variant.
- **Phase 4 — theory.** Projection-onto-`G`-invariants alignment theorem + finite-M bias bound.
