# HANDOFF — orbit-averaged gradients for symmetric NeSy (AAAI-27)

*Read this first in a fresh session. Written 2026-07-03. This is the canonical project:
`~/claude-projects/hott-nesy-learning/` (code in `method/`, paper in `paper/`, notes in `notes/`).*

## Where we are (one paragraph)
Sampling-based NeSy (REINFORCE/RLOO, incl. SOTA **NeSyDM**) **collapses** on symmetric-reward
(reasoning-shortcut) tasks — a learning-reliability failure nobody measures. We show (i) the
collapse-rate **grows with the symmetry-group size `|G|`**, (ii) it's a gradient-**direction** failure
(sampled score ⟂ exact gradient early), and (iii) **orbit-averaging the score over the reward's
symmetry group `G`** (a Rao-Blackwellization w.r.t. *reward* invariance) restores direction and, with
a light entropy stabilizer, gives **reliable learning across the whole `|G|` range**; ablation shows
orbit-averaging is **necessary**. Novelty gate PASSED (full-text read of the two closest papers).

## Key verified results (details in ORBIT_RLOO.md)
- **Stage-1 figure (symmetry-size):** has-a-repeat, n=4, β=0.01 fixed, vary value support V (`|G|=V!`):
  vanilla escape/10 = 10,10,10,10,9,**7** as V=4→10; orbit = **10/10 across all V**. Divergence at large `|G|`.
- **Ablation (n=4/5/6):** orbit-only 4/7/5, entropy-only 7/5/4, **orbit+entropy(β=0.01) 10/10/10** →
  orbit-averaging is necessary; entropy alone insufficient.
- **Mechanism:** cosine-to-exact-gradient early: vanilla 0.11 vs orbit 0.99; grad_std comparable → it's
  DIRECTION, not variance.
- Real NeSyDM graft (`simple_nesy_diff.py`, gated by `orbit_M`) did NOT transfer on has-a-repeat
  (bottleneck is NeSyDM's own machinery, not score misdirection) — Phase 3 to diagnose.

## THE OPEN DECISION (do first, with FZ) — scope
- **(A) Analysis/method paper (C1–C3):** the collapse characterization + `|G|` figure + mechanism +
  orbit-averaging fix + ablation. **Largely in hand.** Needs: one external-benchmark result + finish
  the alignment theorem + write-up.
- **(B) + "beat NeSyDM" (C4):** requires **Phase 3** (why the graft didn't transfer — ablate NeSyDM's
  1/WMC estimator / w-denoising / diffusion) then **Stage 2** (joint/DiT perception + orbit-averaging +
  orbit-entropy). Bigger, higher-ceiling, riskier.
FZ leaning unclear — resolve before heavy new experiments.

## Next steps (prioritized)
1. **Scope decision** (A vs B) with FZ.
2. **Related Work first** (stable section). Build `paper/references.bib` STRICTLY: **published version
   via doi2bib** (resolving DOI); DBLP/proceedings if no DOI; arXiv ONLY if unpublished. **If a ref
   can't be resolved, hand it to FZ — do NOT invent.** Verified arXiv IDs + the differential are in
   PAPER_FRAMING.md. Full-read every `[SRCH]` paper before citing.
3. **External-validity experiment:** RSBench **MNLogic** (symmetric CNF → `S_V`-compatible) is the fit;
   **MNAdd is NOT** (sum needs a sum-preserving group, not `S_V`). `countrss` quantifies `|G|`.
4. **Finish the alignment theorem** (projection onto `G`-invariants; finite-M bias bound) — drafted in
   ORBIT_RLOO.md.
5. If scope B: **Phase 3** (NeSyDM ablation) → **Stage 2** (joint perception; this is where orbit-entropy
   becomes real — it's a no-op on a product perception).
6. Quick polish: **2-D V×n sweep** to dramatize the Stage-1 divergence.

## Paper
- `paper/main.tex` = **byte-exact AAAI-27 anonymous template** (`aaai2027.sty/.bst`, `\documentclass`
  from `AnonymousSubmission2027.tex`). `paper/` is a nested Overleaf git repo.
- Follow `WRITINGPROCEDURE.md` (section-by-section: discuss→draft→review; `\todo{}` for missing
  cites/data) and `WRITINGSTYLE.md` (active voice, no title case, claims cited/supported). Discussion +
  Conclusion last. Keep the PDF compilable.

## Workflow (IMPORTANT)
- **Edit code here** (`~/claude-projects/hott-nesy-learning/method/`), **run on the workstation**
  (`10.74.250.168`, 2× RTX 4090) under **`~/Git/hott-nesy-learning/method/`**: `scp` the `.py`/`.sh`
  there → run (use BOTH GPUs, `CUDA_VISIBLE_DEVICES`) → results/predictions/logs in `runs_orbit/` on
  the workstation. Every run saves per-instance predictions + training logs (hygiene rule).
- Main experiment file: `method/groupavg_rloo.py` (has `--V` symmetry-size, `--beta`/`--anneal` entropy,
  `--methods`, `--balanced`, orbit-averaging in `rloo_loss`). Analysis: `method/escape_stats*.py`.
- NeSyDM graft: `~/Git/neurosymbolic-diffusion/` (both machines).
- Compute also: `unimatrix` = Slurm cluster (`unimatrix@10.72.186.139`, workdir `/storage/zhapacfp/`,
  sbatch/srun) — **needs setup** (no uv/repos) before use.

## Salvageable legacy (`method/legacy/`)
- `rs_mixed.py` — has a **real diversity-trained BEARS baseline** (a planned baseline).
- `rs_cards.py` / `rs_cards_multi.py` — **playing-card orbit task** (value-map orbits) = candidate
  more-complex task. These are the earlier *symmetrization-for-calibration* angle (ties NeSyDM), not the
  gradient-score direction.

## Other notes in this dir
- **ORBIT_RLOO.md** — full results, mechanism, alignment theorem draft, literature review + novelty gate.
- **PAPER_FRAMING.md** — paper skeleton: claims, claim→evidence map, section outline, grounded related
  work + differential, verified arXiv IDs, citation policy.
- **LIFTED_WMC_RESULT.md** — the exact-WMC-beats-sampling (has-a-repeat) foundation.
- **PAPER_PROPOSALS.md** — earlier proposal framing.
- Reference PDFs (in `~/claude-projects/project-tracking/pdfs/`): `vandenbroeck2011_lifted_foknowledge_compilation`
  (lifted WMC), `constraint_based_reasoning_shortcuts`. Key cites: Chen–Dobriban 1907.10905 (our RB
  foundation), Orbit-Diffusion 2502.09890 (differentiate), NeSyDM 2505.13138, RSBench 2406.10368,
  Marconato RS 2305.19951, BEARS 2402.12240.

## Memory (auto-loaded): orbit-rloo-direction, repo-layout, citation-policy-doi2bib, communication-be-concise.
