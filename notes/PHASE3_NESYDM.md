# PHASE 3 (scope B) — why orbit-averaging did not transfer to real NeSyDM

*Started 2026-07-03. Scope-B work (aspirational C4: beat NeSyDM). Kept SEPARATE from scope-A's
message (C1–C3): this note does not touch HANDOFF/ORBIT_RLOO's narrative. A = the collapse
characterization + orbit-averaging fix on our own RLOO; B = grafting orbit-averaging into SOTA
NeSyDM and beating it.*

## The observation that started Phase 3
The real NeSyDM graft (`orbit_nesydm.py`, gated by `model.orbit_M`) did NOT improve over vanilla
NeSyDM on has-a-repeat (n=4). Re-reading the old `runs_orbit_nesydm/n4_orbitM{0,16}/train.log`:
loss sits at ~1.1 **every epoch, for both M=0 and M=16** — it never moves. So the story is not
"orbit-averaging failed to help a learning model"; it is **two separate failures**:

- **H1 (machinery / flat objective).** Vanilla NeSyDM's loss is flat on has-a-repeat — the model
  never learns the concept, so there is no correct gradient *direction* for orbit-averaging to
  restore. If H1 holds, the graft was tested on a model that wasn't training in the first place.
- **H2 (carry-over ESS collapse).** Even when there IS a gradient, the graft's own diagnostic
  comment predicts it degenerates: in NeSyDM's masked diffusion, already-unmasked ("carried-over")
  positions are one-hot, so `log q(sigma.w) -> -inf` for any relabeling sigma that moves them.
  The self-normalized softmax over the orbit then collapses onto the identity permutation
  (`orbit_ess ~ 1`), and orbit-averaging reduces to vanilla. The old runs never logged
  `orbit_ess`, so this was never measured.

## The graft (what it actually does) — `simple_nesy_diff.py`
- `SimpleNeSyDiffusion.loss` = `L_y_denoising + w_denoise_weight*L_w_denoising
  - entropy_weight*q_entropy + entropy_weight*L_entropy_denoising`.
- The RLOO score enters only through `L_y_denoising` via `rloo_loss(log_probs_SB, reward_SBY)`.
- `rloo_loss` uses the CatLog "1/WMC" trick: it returns `log((mu - rho).detach() + rho + eps)`,
  an estimate of the gradient of -log WMC (the 1/WMC factor comes out as an interpretable semantic
  loss). On a **diffuse** reward (has-a-repeat: ~0.5 of random n=4 worlds already satisfy it) mu is
  near 0.5 and nearly constant, so this term may carry little direction — a third suspect.
- Orbit graft (lines 128–144): for `orbit_M>0`, draw M relabelings sigma in S_V, replace the score
  `sum_w log q(w)` with the q-weighted average `sum_M softmax(log q(sigma.w)) * log q(sigma.w)`, and
  record `orbit_ess = mean(1 / sum_M wts^2)`. ESS ~1 => collapsed to identity; ESS ~M => full
  averaging.

## The diagnostic run (in flight)
`expressive/experiments/mnist_op/phase3_diag.py` (deployed on workstation) instruments the SAME
setup but writes per-epoch to `runs_orbit_nesydm/phase3_n4_orbitM{0,16}/train.log`:
total loss, **L_y**, **L_w**, var/unmask entropy, **reward_mean** (avg constraint sat), var
violations, **concept_acc of the variational sampler (train)**, var_acc_y, **orbit_ess**, and
eval concept/label acc + ECE every 2 epochs. n=4, 12 epochs, detached (`setsid`), M=0 on GPU0 /
M=16 on GPU1.

### What the columns will tell us
- `concept_acc_train` climbing while `reward_mean` ~ const => model IS learning concepts; flat loss
  is just the diffuse-reward plateau (H1 refuted, good sign for grafting).
- `concept_acc_train` stuck at chance => H1 confirmed: NeSyDM machinery not training here; fix the
  machinery (lr / w_denoise_weight / variational_K,T / entropy schedule) BEFORE judging the graft.
- `orbit_ess` ~ 1 for M=16 => H2 confirmed: carry-over kills the orbit. Fix = average over
  relabelings of the FREE (still-masked) positions only, or move orbit-averaging out of the
  denoiser score into the y-constraint reward channel.

## RESULT (diagnostic done, n=4, 12 epochs, M=0 and M=16)
Logs: `runs_orbit_nesydm/phase3_n4_orbitM{0,16}/train.log` (+ `preds.npz`).

| signal | M=0 (vanilla) | M=16 (orbit) | reading |
|---|---|---|---|
| `concept_acc_train` (all epochs) | ~0.10 | ~0.10 | **chance (10 digits) — never learns concepts** |
| `var_acc_y` (all epochs) | **1.000** | **1.000** | variational sampler ALWAYS satisfies the label |
| `reward_mean` | ~0.65 const | ~0.65 const | diffuse reward, no movement |
| `L_y` / `L_w` / loss | flat ~1.13 / ~2.28 / ~1.1 | flat | objective is stationary from epoch 0 |
| `orbit_ess` (of M=16) | — | swings 1.0–12.0, mean ~5 | orbit only PARTIALLY collapses (H2 partial, not primary) |
| TEST concept / label / ECE | 0.101 / 0.502 / 0.0004 | 0.098 / 0.502 / 0.0001 | chance concepts, constant-0.5 label |

**Verdict — H1 confirmed and it IS the reasoning shortcut (on-message for scope A).** NeSyDM finds a
label-only solution (`var_acc_y`=1) with concept accuracy at chance and predicts a constant ~0.5 for
has-a-repeat. The loss is flat because that shortcut is a *stable optimum* of NeSyDM's objective, so
there is no correct gradient direction for orbit-averaging to restore — which is why the graft did not
transfer. H2 (carry-over ESS collapse) is only partial (ESS averages ~5/16), so it is NOT the primary
cause; H1 is. This means NeSyDM collapses into the SAME reasoning shortcut our RLOO does — which
strengthens C1 (the collapse is method-general, incl. SOTA), not just an RLOO artifact.

## Next
1. **Reframe for the paper (A-supporting):** NeSyDM's collapse = concept-acc at chance while the
   label constraint is trivially satisfied — add as a data point to C1 (collapse is not RLOO-specific).
   This does NOT change A's message; it reinforces it. (Do NOT edit HANDOFF/ORBIT_RLOO narrative
   without FZ; note it here.)
2. **For C4 (beat NeSyDM), the real problem is escaping the shortcut, not fixing the score direction
   of a learning model.** Options: (a) add concept pressure / stronger entropy schedule so vanilla
   NeSyDM leaves the shortcut, THEN test whether corrected orbit-averaging keeps it out; (b) fix H2
   (average over FREE/still-masked positions only, respecting carry-over unmasking) so orbit ESS is
   full — needed regardless, but insufficient alone given H1.
3. Sanity check: does vanilla NeSyDM learn a NON-symmetric MNIST task (e.g. MNAdd) with this same
   config? If yes, it isolates the failure to the symmetric reward (RS), not a config bug — the
   cleanest control for the C1 claim. Cheap follow-up run.
4. Keep A intact: C1–C3 and the ORBIT_RLOO results stand on our own RLOO regardless.

## 10-SEED ESCAPE ABLATION (2026-07-04, ibex, has-a-repeat n=4, 12 epochs) — C4-via-graft FAILS
Full 2x2 x 10 seeds on REAL NeSyDM, identifiability-safe metrics. label_acc base rate ~0.50 (balanced).

| cell | label_acc (mean±sd) | escape@0.70 | eq_pattern_acc | concept_acc_modG |
|---|---|---|---|---|
| vanilla (M0, low-ent)        | 0.506 ± 0.013 | **0/10** | 0.310 | 0.159 |
| orbit (M16, low-ent)         | 0.501 ± 0.008 | **0/10** | 0.298 | 0.156 |
| entropy (M0, ent0.1+denois)  | 0.497 ± 0.008 | **0/10** | 0.316 | 0.152 |
| orbit+entropy (M16, ...)     | 0.502 ± 0.000 | **0/10** | 0.232 | 0.134 |

**ALL four cells collapse (label_acc ~0.50, 0% escape), including orbit+entropy.** Even on the
identifiable metrics (eq_pattern_acc low ~0.3, concept_acc_modG ~0.15 ≈ chance) the model recovers
nothing — so the failure is NOT the unidentifiability ceiling, it is real collapse. **The naive graft
(orbit-averaging + NeSyDM's own entropy knob) does NOT rescue NeSyDM.**

**Honest reading + caveats.**
- Confirms Phase-3's H1 at 10 seeds: NeSyDM's shortcut is a stable optimum its own machinery falls into;
  the score-direction fix (orbit-averaging) has no purchase. Reinforces C1 (SOTA collapses too).
- Does NOT prove orbit-averaging can't ever help NeSyDM, because two principled levers are UNtested:
  (1) **H2 not fixed** — the graft averages over ALL positions, so carry-over unmasking partially
  collapses the orbit (ESS ~5/16, measured earlier); the correct fix averages over FREE positions only.
  (2) NeSyDM's `entropy_weight` is NOT the same lever as our RLOO's entropy stabilizer (it weights
  q/denoising entropy, not the policy entropy); 0.1 may be the wrong knob/scale.
- Contrast: our OWN clean RLOO (groupavg_rloo) DID reach reliable escape with orbit+entropy (Stage-1:
  orbit+β0.01 → 10/10). So orbit-averaging WORKS in the clean method; the blocker is NeSyDM-specific.

**Strategic implication.** Lead the paper/external-validity with the CLEAN method (orbit-averaging works,
C1+C3, reliable). Treat NeSyDM/C4 as: "SOTA also collapses; the naive graft doesn't rescue it — a
faithful fix needs free-position orbit-averaging (H2)." Try H2 (task #4) but don't gate the paper on it.

## CAVEAT (FZ, 2026-07-04) — the control metric must be identifiability-aware
has-a-repeat is **concept-(value-)unidentifiable**: the label is invariant under relabeling the digit
values, so raw concept-acc ~0.10 is PARTLY the identifiability ceiling, NOT purely collapse. So the
naive control framing "concept-acc 0.72 (add) vs 0.10 (repeat)" is confounded — do not use it as-is.
- Split has-a-repeat into: **unidentifiable** = digit values; **identifiable** = the equality pattern
  (which images match) and hence the LABEL (repeat vs not, learnable by comparing images).
- The genuine collapse shows on the IDENTIFIABLE target: NeSyDM label-acc = **0.502 (chance)**, constant
  ~0.5 prediction — it fails even where success is possible. THAT is the un-confounded evidence.
- **Fix the control comparison** to identifiability-safe metrics: **label accuracy** (possible in both
  tasks) and/or **concept accuracy up to G** (best over relabelings / equality-pattern recovery — the
  quantity orbit-averaging actually targets). Raw concept-acc only valid for the identifiable addition
  side. TODO: enable y_acc in phase3_control_add.py (currently nan: simple_model gates it out) so we
  have addition label-acc, and report has-repeat via label-acc + concept-acc-mod-G.
