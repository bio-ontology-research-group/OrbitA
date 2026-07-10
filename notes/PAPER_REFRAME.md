# Paper reframe plan (collapse-story -> sample-efficiency story)

Decided 2026-07-08: the old narrative (bistable collapse that grows with |G|, entropy stabilizer
necessary) is retracted by the fair-evaluation + graph results. Full contributions reframe before
writing. `paper/main.tex.bak` holds the old version. Process: WRITINGPROCEDURE.md section-by-section
(discuss -> draft -> review); keep template + Background + Prop 1-3 statements + bib + table scaffolding,
rewrite abstract/intro/contributions/method-narrative wholesale, update experiment numbers/baselines.

## Method name
**OrbitA** (orbit-averaging over the reward symmetry) -- provisional, FZ 2026-07-08. Always write with
capital A ("OrbitA", never bare "Orbit") to stay distinct from NVIDIA Isaac ORBIT (crowded ML namespace;
no method named OrbitA, so risk is dilution not clash). Define explicitly on first use.

## Spine (one-sentence claim)
Orbit-averaging, a Rao-Blackwellization of the sampled NeSy gradient over the reward's symmetry group,
is a more sample-efficient estimator than RLOO, IndeCateR, and NeSyDM under reasoning shortcuts, at no
extra program-evaluation cost, and it matters most where exact inference is intractable.

## Proposed contributions (phenomenon -> method -> condition -> validation)
- **C1 (reliability/sample-efficiency failure + metric).** Under reward symmetry, sampling-based learners
  (RLOO, IndeCateR, NeSyDM) need large sample budgets to learn reliably and fail at small budgets. We
  quantify with an escape/#converged reliability metric (prior RS work reports mean concept quality).
- **C2 (orbit-averaging + machine-checked theory).** Averaging the score over the reward symmetry removes
  the reward-irrelevant component. Lean 4: unbiased; variance smaller by EXACTLY the within-orbit variance
  (equality, `second_moment_gap_eq`/`var_gap_eq`); program-evaluation cost INDEPENDENT of M (<=K, not M*K;
  `OrbitCost.rewardEvalCost_indep_M`/`_le_K`). Genuine efficiency, not "just more samples."
- **C3 (explicit measurable condition).** Helps when within-orbit variance is large, nothing when near
  zero; measurable before committing (cosine diagnostic).
- **C4 (validation incl. intractable regime).** On reward-symmetric tasks, including graph tasks where
  exact inference is #P/NP-hard and DeepProbLog cannot execute (measured OOM), orbit-averaging is the most
  sample-efficient/reliable at small budgets vs RLOO/IndeCateR/NeSyDM; negatives (easy perception, sparse
  reward) confirm scope.

## Old -> new mapping
- old C1 (bistable collapse grows with |G|) -> RETRACTED; reframed as C1 sample-efficiency/reliability.
- old C2 (cause is direction, NOT variance) -> DROPPED (conflicts with the variance/efficiency story);
  the cosine diagnostic survives as the measurable proxy in C3.
- old C3 (orbit repairs under within-orbit-variance condition, machine-checked) -> C2 + C3, strengthened.
- old C4 (entropy stabilizer necessary, Prop 4) -> REMOVED entirely (entropy not used; didn't hold up).
- old C5 (experimental validation) -> C4, now with intractable-regime tasks + NeSyDM/DeepProbLog baselines.

## Open decisions (to settle at drafting)
1. Lead framing: "reliability under reasoning shortcuts" vs "sample-efficient estimation for
   intractable-inference NeSy" (lean: the latter as the hook).
2. Keep the cosine/direction diagnostic (reframed as within-orbit-variance proxy) or drop it (lean: keep,
   reframed; depends on whether the cosine numbers still hold up).
3. |G|-scaling: soften "benefit grows with |G|" to "grows with the within-orbit variance" (the condition).
4. NeSyDM row is a `\todo` placeholder until the ibex runs land.

## Evidence status
- C1, C3: in hand. C2: fully machine-checked + committed (OrbitRB.lean, OrbitCost.lean).
- C4: in hand EXCEPT (a) NeSyDM rows (running on ibex), (b) DeepProbLog OOM figure (measuring on
  workstation: V=3 0.62GB/0.25s, V=4 10.3GB/200s, V=5/6 pending).
- Theorem TODO still open: finite-M variance law Var[O_M]=Var[V]-Delta(M-1)/M (harder Lean; optional).

Waiting for NeSyDM + DeepProbLog results before drafting (per FZ 2026-07-08).

## Post-grid follow-up: NeSyDM + OrbitA (re-test skeptically)
Phase 3 found the NeSyDM+orbit graft "did not transfer" (H1: NeSyDM never identifies the concept under
unidentifiability, so no direction to fix; H2: orbit ESS collapses to identity -> orbit becomes vanilla).
BUT that was the OLD harness, has-a-repeat ONLY, and H2 (`orbit_ess`) was NEVER MEASURED -> inconclusive
for the current setting, not a settled negative (FZ 2026-07-08: give it the benefit of the doubt).
Re-attempt checklist when we take it up: (1) LOG orbit_ess (measure H2); (2) if the orbit softmax
collapses to identity, temper it / use uniform orbit weights; (3) test on the GRAPH tasks (conn/col3),
where standalone OrbitA wins clearest and NeSyDM collapses hardest (0/7). Also: ironclad sanity check that
NeSyDM's diffusion/entropy loss terms are nonzero (add per-component logging) -> confirm NeSyDM != a
silent vanilla-RLOO no-op. Optional extension, not a blocker for the standalone OrbitA story.

## NeSyDM + OrbitA A/B result (2026-07-09) -- MEASURED negative, H1 confirmed
Graft: orbit-average NeSyDM's score over S_V, UNIFORM weights (wts=1/M) so orbit_ess = M exactly.
A/B array 48459536: task{repeat,conn,col3} x K{8,16} x arm{M=0, M=16 uniform} x 8 seeds.
- orbit_ess = 16.0 on EVERY epoch/seed/cell -> H2 (softmax->identity collapse) PROVABLY ELIMINATED.
- Still collapses: label ~0.50, 0/8 converged EVERY cell BOTH arms; concept acc near chance, no consistent
  orbit effect (+-0.05, sign-flips = noise).
- => Limiter is **H1**, measured: NeSyDM's masked-diffusion objective does not identify concepts under a
  relabeling-symmetric reward; averaging the SCORE cannot reach a collapse that lives in the diffusion
  objective. (Standalone RLOO+orbit works; NeSyDM+orbit does not -- the difference is NeSyDM's architecture.)
Paper: Discussion limitation updated with this measured result.

## Corrected framing: identifiability vs coupling (why NeSyDM works on addition, not here)
Two DISTINCT couplings, do not conflate:
- **Perception dependency**: is p(w|x) (concepts given INPUT alone) factorized? Separate/clear images -> yes,
  factorized. Ambiguous perception disambiguated by structure -> coupled. (NeSyDM's diffusion axis, loosely.)
- **Reward coupling**: is the label a JOINT function -> p(w|x,y) coupled? Present in addition AND our tasks.
NeSyDM's diffusion is trained toward the LABEL-conditioned posterior p(w|x,y), so it engages the reward
coupling (it does NOT "have nothing to model" on our tasks). The axis that separates addition (NeSyDM works)
from our tasks (NeSyDM collapses) is **IDENTIFIABILITY**:
- Addition: coupled + (weakly) IDENTIFIABLE (sum depends on actual values) -> NeSyDM converges.
- Our tasks: coupled + UNIDENTIFIABLE (relabeling-symmetric reward) -> label-conditioned target spreads over
  relabelings -> NeSyDM's denoising target flips -> collapse (H1). OrbitA is the piece that handles
  unidentifiability.
For a "both methods matter" task: UNIDENTIFIABLE (OrbitA needed) + RICH/multimodal coupling where factorized
sampling is hard (NeSyDM's diffusion needed). Addition is identifiable+simple; our graph tasks are
unidentifiable but coupling simple enough that factorized+OrbitA suffices. **Visual Latin square / Sudoku**
= unidentifiable (digit relabel) + rich all-different coupling -> the testbed where the graft could pay off.

## Antagonism finding: OrbitA vs dependency-modeling are mutually exclusive regimes (2026-07-10)
KEY REFRAME of the NeSyDM limitation -- from "we couldn't improve NeSyDM" to a principled statement.

OrbitA and NeSyDM operate in DIFFERENT SPACES:
- OrbitA lives in the QUOTIENT (relabeling-invariant): averages away everything the reward symmetry moves,
  improves only the reward-relevant component. Benefit GROWS with |G|.
- NeSyDM models the joint over ABSOLUTE concept values (denoises concept tokens in value space).

Punchline: a large value-relabeling symmetry is EXACTLY what makes the absolute-value joint ILL-POSED.
Under S_n-invariant reward, p(w|x,y) spreads equally over all n! relabelings -> no well-defined denoising
target -> NeSyDM collapses (the H1 we measured). The condition OrbitA thrives on (big symmetry -> big
within-orbit variance) is the one that dissolves NeSyDM's object of study. So a task CANNOT be strongly
unidentifiable (OrbitA regime) AND have a well-posed absolute-value joint (NeSyDM regime) simultaneously.
They are antagonistic BY CONSTRUCTION, not by our failure to engineer.

Empirics confirm: NeSyDM works where (near-)identifiable (addition -- sum ties values to reality),
collapses everywhere with large value-symmetry (has-a-repeat, graphs, Latin). No counterexample.

LOOPHOLE / future work: antagonism is specific to modeling the joint over ABSOLUTE values. A method
modeling dependencies in the QUOTIENT (relabeling-invariant relational structure -- which concepts share a
value, not which value) could coexist with OrbitA. No standard baseline does this; it's the natural next
step and matches the quotient/groupoid view of NeSy inference (HoTT line -- watch self-citation on anon
submission). Flag as future work, don't chase.

=> This is a BETTER paper story than a positive graft. Fold into Discussion as the principled NeSyDM
limitation. Explains the measured collapse rather than just reporting it.
