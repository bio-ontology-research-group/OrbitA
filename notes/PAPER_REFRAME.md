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
