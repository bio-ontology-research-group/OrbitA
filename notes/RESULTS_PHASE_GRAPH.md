# Results of record — small-K reliability / sample-efficiency of orbit-averaging (branch orbit-vs-indecater-scale)

Consolidated 2026-07-07. All runs: NLL control-variate objective (grounded on catlog), proper
train/val/test (select epoch by val, report test), best-over-training retired in favor of val-selection.
Estimators are byte-identical across tasks (`groupavg_rloo.py`); only phi + data-gen change.

## The claim, scoped honestly
On tasks with a reward symmetry, **orbit-averaging (Rao-Blackwellizing the REINFORCE score over the
reward's symmetry group) is markedly more sample-efficient and reliable than vanilla RLOO and IndeCateR
at small sample budgets K** — *when the perception is hard enough that gradient variance is the
bottleneck*. It does NOT help when perception is easy (variance isn't the bottleneck).

## 1. MNIST has-a-repeat (n=4, V=10, S_10) — proper val/test, 8 seeds, test @ best-val
NLL loss:
| K | rloo | indecater | orbit |
|---|------|-----------|-------|
| 4 | 0.626+-0.18 | 0.576+-0.15 | **0.901+-0.14** |
| 8 | 0.745+-0.23 | 0.862+-0.20 | **0.978+-0.003** |
| 16| 0.869+-0.18 | 0.789+-0.22 | 0.978+-0.002 |
| 64| 0.922+-0.15 | 0.972+-0.02 | 0.979+-0.002 |

Orbit is reliable (sigma~0.003) at small K where rloo/indecater are erratic (sigma~0.15-0.23). The
LINEAR objective is uniformly weaker (so the effect is NOT a loss artifact; NLL is where orbit shines).
Result is unchanged vs test-peeking best-over-training -> not a metric artifact.

## 2. Synthetic has-a-repeat (scale_synth, MLP on noisy prototype embeddings), 8 seeds
orbit-rloo gap ~= 0 across the whole K x V x noise grid (V in {20,50,100}, noise in {0,0.5,1,2},
K in {2..64}). The earlier "+0.175 at K=2" was a 3-seed fluke. **Diagnosis:** the synthetic perception
is too *easy to learn* (even a wild small-K gradient trains the MLP), so estimator variance is not the
bottleneck. The `noise` knob makes inputs noisy but the input->concept map stays trivial. This isolates
the effect to PERCEPTION-LEARNING difficulty, not input noise, and not the task/loss (both shared w/ MNIST).

## 3. Kandinsky (RSBench, real scene CNN, S_3 x S_3), K=16, 3 seeds
Perception too easy: both methods hit 1.0 in 1-2 epochs. Orbit no advantage; 1/2 seeds collapsed.
Confirms: easy perception -> orbit unnecessary and its extra machinery can even destabilize. Wrong regime.

## 4. Visual 4x4 Sudoku (16 MNIST cells, S_4, valid-Sudoku reward) -- NEGATIVE, informative
ALL methods flat at chance (0.51) for all epochs, orbit included. **Root cause:** valid-Sudoku is a
universal-conjunctive constraint over 16 cells -> a sampled grid is essentially never valid ->
reward ~0 for positives, ~1 for negatives -> zero gradient signal for ANY sampling method. Orbit
averages the score, not the reward, so it can't densify a sparse reward. **Scope lesson:** sampling-NeSy
(and orbit) needs a DENSE reward (existential/disjunctive); conjunctive-global constraints are
exponentially sparse and unlearnable by sampling.

## 5. Graph-connectivity (14 MNIST images = 7 edges over V=6 nodes; phi = connected; S_6 vertex relabel)
Exact marginalization is #P-hard (network reliability) -> **no cheap exact-WMC baseline; sampling is
genuinely forced** (removes the has-a-repeat "why not just do exact" crutch). K-sweep, 8 seeds,
early-stop (max 1000 ep, patience 120), test @ best-val / #converged(>0.7)-of-8:

| method | K=8 | K=16 | K=32 | K=64 |
|--------|-----|------|------|------|
| orbit     | 0.62 (2/8) | 0.80 (5/8) | 0.81 (5/8) | **0.92 (7/8)** |
| rloo      | 0.50 (0/8) | 0.50 (0/8) | 0.62 (2/8) | 0.68 (3/8) |
| indecater | 0.50 (0/8) | 0.50 (0/8) | 0.50 (0/8) | 0.56 (1/8) |

Orbit dominates at every budget (5/8 at K=16 where baselines are 0/8; 7/8 at K=64 vs rloo 3/8,
indecater 1/8): **2-4x more sample-efficient and far more reliable.** HONEST NUANCE: vanilla is not
hopeless at every budget (3/8 at K=64), so the claim is "far more efficient," not "only orbit works."
Median epochs ran ~120-140 (patience plateau) -> non-converging seeds are genuinely stuck (collapse
traps), not slow.

## 5b. Graph 3-COLORABILITY (same setup; phi = is_3colorable, NP-hard per-world SOLVE; S_6 vertex relabel)
K-sweep, 8 seeds, early-stop, test @ best-val / #converged(>0.7)-of-8:

| method | K=8 | K=16 | K=32 | K=64 |
|--------|-----|------|------|------|
| orbit     | 0.74 (4/8) | 0.74 (4/8) | 0.91 (7/8) | 0.91 (7/8) |
| rloo      | 0.50 (0/8) | 0.56 (1/8) | 0.57 (1/8) | 0.68 (3/8) |
| indecater | 0.50 (0/8) | 0.57 (1/8) | 0.80 (5/8) | 0.92 (7/8) |

**Small K (8,16): orbit uniquely works** (4/8 vs both baselines 0-1/8) -- the sample-efficiency regime.
**Large K (32,64): IndeCateR CATCHES UP** (5/8, 7/8 ~ orbit's 7/8); vanilla RLOO trails throughout (1-3/8).
This is theoretically sensible: IndeCateR is *itself* a Rao-Blackwellization, so with enough samples it
also reduces variance. **Honest framing: orbit is the most SAMPLE-EFFICIENT estimator -- the only one
that works at small budgets; at large budgets the other RB method (IndeCateR) matches it, RLOO lags.**
NOTE: at V=6 the NP-hard solve is cheap in wall-clock (729 colorings enumerated); the expensive-phi-in-
wall-clock argument still needs a phi-cost-vs-V measurement or larger V (EMNIST).

## 6. Entropy stabilizer on graph-connectivity (K=8, beta sweep, 8 seeds)
orbit beta=0 -> 2/8 ; beta=0.02 -> 3/8 ; beta=0.1 -> 0/8. rloo/indecater 0/8 regardless.
Entropy gives at most a marginal, within-noise help and TOO MUCH (0.1) kills learning. **Prop 4 does not
get strong empirical teeth here** — do not over-claim the entropy stabilizer on this task.

## The task-design tension (from the 3-agent search) and where we go next
dense (existential/disjunctive) vs expensive (solve-not-check) vs symmetric (relabeling-invariant) are
in tension. For a FLAT TUPLE, S_V-invariance forces phi through the cheap equality partition. **Escape:
let concepts define a GRAPH and phi be an isomorphism-invariant SOLVE property** (vertex relabel = S_V).
At a combinatorial PHASE TRANSITION, ~50% YES (dense) coincides with the solver-hardness peak (expensive).

**The "orbit = larger K" objection is now visible in the connectivity data** (orbit at K=16 ~ vanilla at
K>>64). Connectivity CANNOT rebut it because its per-world phi (BFS on 6 nodes) is cheap -> "just use
larger K, it's free." **Colorability is the necessary next task:** phi = "is G(w) 3-colorable" is an
NP-hard per-world SOLVE, so orbit's effective-K-for-free is paid in expensive solver calls, and
vanilla-at-larger-K costs many times more compute. (Caveat: at V<=10 even NP-hard solves are fast in
wall-clock; the expensive-phi point may need a phi-cost-vs-V measurement or larger V via EMNIST.)

Non-starters ruled out: MNIST-addition (cheap+tractable+asymmetric), Warcraft path (sparse+asymmetric),
Sudoku (sparse). Established-but-weaker: scaled Kand-Logic (cheap per-world phi), CLUTRR (entity- not
value-relabel, GNN-default). See the search transcripts for the full landscape.

## Baselines

### DeepProbLog (exact WMC ceiling) -- intractability MEASURED (workstation, 2026-07-08)
ExactEngine = PySDD knowledge compilation + weighted model counting; encoding mirrors graph_train.py
(V=6, M_EDGES=7, `connected`). Correctness cross-checked: V=3 ExactEngine P(connected) matches brute-force
enumeration. CPU-only; each config wrapped in `/usr/bin/time -v` + `ulimit -v` 220GB cap + 30-min timeout;
workstation 251.5 GB RAM. Scaling of a SINGLE connectivity marginal:

| V | edges | world space | compile+solve | peak RSS | outcome |
|---|-------|-------------|---------------|----------|---------|
| 3 | 4 | 6.6e3  | 0.25 s | 0.62 GB  | solved (P=0.737) |
| 4 | 5 | 1.05e6 | 200 s  | 10.32 GB | solved (P=0.607) |
| 5 | 6 | 2.44e8 | timeout | 159.44 GB | FAILED (30-min timeout) |
| **6 (our task)** | 7 | 7.84e10 | timeout | **184.78 GB** | **FAILED (30-min timeout, 73% of cap, still climbing)** |

Blow-up ~800x time / ~17x memory for one extra vertex (V=3->4). **Exact WMC fails one vertex BELOW the
real task (V=5), so our V=6 task cannot be run exactly at all** -- sampling is forced. has-a-repeat (10^4
worlds) solves instantly, so it remains the tractable ceiling; the graph tasks are past the #P/NP wall.
Repro: `~/Git/deepproblog/src/run_connectivity.py`, `run_scaling.sh`; logs in `conn_scaling/`.
Paper sentence drafted (theory NP/#P-hardness + this measured OOM). Colorability not run (strictly harder
than connectivity, would fail at least as early).

### NeSyDM (sampling competitor) -- DONE (ibex 48338881, epochs=1000 patience=120, FAIR protocol; 2026-07-08)
Grid: task x lr{3e-4,1e-3,3e-3} x K{8,16,32,64} x 8 seeds; our CNN + our phi (verbatim), diffusion internals
at repo defaults. NeSyDM's CORE estimator IS RLOO (`simple_nesy_diff.py:rloo_loss`), wrapped in masked
diffusion; so it is comparable to vanilla RLOO (and behaves like it). Best (lr,K) per task, test /
#converged(>=0.9)-of-seeds:
- **has-a-repeat**: best lr=3e-4 K=32 -> 0.679 (3/8). Erratic; most cells collapse (~0.50), a few seeds
  escape. (Comparable to / slightly worse than vanilla RLOO -- diffusion machinery doesn't rescue it.)
- **connectivity**: 0/N at EVERY cell, flat at chance (~0.497), concept acc at chance (~1/6). COMPLETE
  collapse. conn K=8 ran 165 epochs flat -> genuine failure, not under-training.
- **3-colorability**: best lr=3e-4 K=16 -> 0.618 (1/4). Near-complete collapse (0-1/8).

vs **OrbitA**: has-a-repeat ~8/8 (0.978); conn 2/8->7/8 (with K); col3 4/8->7/8. **OrbitA >> NeSyDM on all
three**, completely so on the graph tasks. NeSyDM's rejection sampler (`reject_sample_w_0`) made conn/col3
at K>=32 COMPUTATIONALLY INFEASIBLE (2.5-3.5 h/cell for ~6 flat-at-chance epochs -> cancelled), itself a
practicality mark against it. Sanity: diffusion path active (multi-term loss fluctuates; concept acc = chance
on collapsed seeds), not a silent vanilla-RLOO no-op.

## Concept accuracy (up-to-relabeling), final pass 2026-07-09
Best global value-permutation (Hungarian) then accuracy; the reasoning-shortcut concept metric. Shows
OrbitA recovers CONCEPTS (not just the label); baselines and NeSyDM collapse at the concept level too.
Format: concept_acc / label_acc / #conv(>0.7 of 8), per (task, method), K-sweep.

- **OrbitA**: has-a-repeat 0.85->0.98 concept (7-8/8); conn 0.67->0.75 (4-5/8); col3 0.77->0.995 (5-8/8).
  Concept accuracy TRACKS label accuracy -> recovers the true concepts up to relabeling.
- **RLOO / IndeCateR**: concept ~0.24-0.56 on graphs where they collapse (0-1/8); IndeCateR catches up on
  col3 at K>=32 (concept 0.83->0.91). has-a-repeat both erratic.
- **NeSyDM** (best-per-config): concept ~= CHANCE everywhere -- col3 K8 0.169, conn K8 0.201, hasrep 0.18-0.29;
  label ~0.50, 0-1/8 converged. Collapses at concept AND label level.

CAVEAT: final-pass graph label numbers differ from the original K-sweep (high seed variance; connectivity
bistable at ~60% escape). Connectivity being re-run at 16 seeds (job 48456623) to tighten. Reconcile all
table numbers to the final pass (predictions+checkpoints on disk) once conn-16 lands.

## FINAL 16-seed results of record (2026-07-09) -- reconcile paper tables to THESE
All main estimators (orbit/rloo/indecater) at 16 seeds; format label_acc(#conv>0.7 of 16), concept in text.
NeSyDM A/B at 8 seeds (collapses regardless of seed count).

### Connectivity (S_6, #P-hard)
| method | K=8 | K=16 | K=32 | K=64 |
| orbit     | 0.651(5/16)  | 0.804(10/16) | 0.894(13/16) | 0.894(13/16) |
| rloo      | 0.528(1/16)  | 0.498(0/16)  | 0.590(3/16)  | 0.590(3/16)  |
| indecater | 0.497(0/16)  | 0.497(0/16)  | 0.497(0/16)  | 0.528(1/16)  |
orbit concept: .567/.733/.871/.873. OrbitA dominates decisively; baselines ~fail. (16 seeds resolves the
earlier 8-seed noise: orbit 13/16 at K>=32, clean.)

### 3-Colorability (S_6, NP-hard)
| method | K=8 | K=16 | K=32 | K=64 |
| orbit     | 0.761(9/16)  | 0.855(12/16) | 0.887(13/16) | 0.971(16/16) |
| rloo      | 0.532(1/16)  | 0.620(4/16)  | 0.738(8/16)  | 0.707(7/16)  |
| indecater | 0.504(0/16)  | 0.590(3/16)  | 0.831(11/16) | 0.945(15/16) |
orbit concept: .725/.839/.911/.995. OrbitA best at small K; IndeCateR CATCHES UP at K>=32 (honest nuance);
RLOO trails throughout.

### has-a-repeat (S_10) -- K in {4,8,16,64}
| method | K=4 | K=8 | K=16 | K=64 |
| orbit(rloo_orbit) | 0.906(14/16) | 0.883(13/16) | 0.978(16/16) | 0.978(16/16) |
| rloo              | 0.603(4/16)  | 0.754(9/16)  | 0.793(10/16) | 0.917(14/16) |
| indecater         | 0.617(4/16)  | 0.791(10/16) | 0.885(13/16) | 0.979(16/16) |
orbit concept: .862/.816/.983/.984. OrbitA reliable at all K; baselines climb with K.

### NeSyDM vs NeSyDM+OrbitA (8 seeds) -- ALL COLLAPSE
conn/col3/hasrep, K=8,16: nesydm AND nesydm+orbU both label~0.50, concept near chance, 0/8 converged.
orbit_ess=16 (H2 eliminated) -> limiter is H1. No orbit effect.
