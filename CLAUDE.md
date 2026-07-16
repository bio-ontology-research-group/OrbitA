# CLAUDE.md — hott-nesy-learning

Research project: **orbit-averaged gradients for symmetric neuro-symbolic (NeSy) learning**,
targeting **AAAI-27**. Sampling-based NeSy (RLOO / NeSyDM) collapses on reasoning-shortcut
(symmetric-reward) tasks; averaging the REINFORCE score over the reward's symmetry group fixes it.

## Start here
**Read `notes/HANDOFF.md` first** — it has the current state, the open scope decision, next steps, and
the results. Then `notes/ORBIT_RLOO.md` (full results + theory + literature) and
`notes/PAPER_FRAMING.md` (paper skeleton + grounded related work).

## Layout
- `method/` — experiment code. Main: `groupavg_rloo.py` (orbit-averaged RLOO; flags `--V` symmetry-size,
  `--beta`/`--anneal` entropy, `--methods`, `--balanced`). Analysis: `escape_stats*.py`. `method/legacy/`
  = archived earlier experiments (has a BEARS baseline + a playing-cards orbit task).
- `paper/` — the **AAAI-27** paper (`main.tex` = byte-exact AAAI-27 anonymous template; nested Overleaf
  git repo; gitignored by parent).
- `notes/` — working notes (HANDOFF, ORBIT_RLOO, PAPER_FRAMING, LIFTED_WMC_RESULT, PAPER_PROPOSALS).

## Workflow (experiments run on a REMOTE, not the laptop)
Edit code **here**; run on the **workstation** = `10.74.250.168` (2× RTX 4090), which keeps its copy
under **`~/Git/hott-nesy-learning/method/`**: `scp` the `.py`/`.sh` there → run (use BOTH GPUs via
`CUDA_VISIBLE_DEVICES`) → results/predictions/logs land in `runs_orbit/` on the workstation. NeSyDM
graft lives in `~/Git/neurosymbolic-diffusion/` on both machines.

**Experiment hygiene:** every run writes its **training log to a file** and saves **raw per-instance
predictions** to disk; compute metrics *from* those files. If it's not on disk, it didn't happen.

## Compute (where experiments run)
Fernando codes on his laptop but runs experiments on a remote: **workstation** = `zhapacfp@10.74.250.168`
(2× 4090; primary), **unimatrix** = `unimatrix@10.72.186.139` (Slurm cluster, workdir `/storage/zhapacfp/`,
sbatch/srun — needs uv/repo setup first), **ibex** = `glogin.ibex.kaust.edu.sa` (KAUST Slurm). Don't run
heavy jobs on the laptop.

## Paper writing
Follow `WRITINGPROCEDURE.md` (section-by-section: discuss → draft → review; `\todo{}` for missing
cites/data; Discussion + Conclusion last; keep the PDF compilable) and `WRITINGSTYLE.md` (active voice,
no title case, every claim cited or empirically supported). **References: STRICT** — cite the published
version via **doi2bib** (resolving DOI); DBLP/proceedings if no DOI; arXiv only for unpublished. **If a
reference can't be resolved, hand it to Fernando — never invent a citation.**

**AAAI-27 submission rules: `paper/INSTRUCTIONS.txt`** (the Main Track CFP). Verify the paper against it
before submission. Key hard limits: **≤7 pages of main content** (including all figures, tables, and the
appendix), **max 9 pages total**, and **pages 8–9 are references only** — so the appendix must sit *before*
`\bibliography`, not after. Also: reproducibility checklist is required; remove the `todonotes` package and
all `\todo{}`/`\todoai{}` markers before submitting; anonymous submission (mind self-citations, e.g. the
HoTT line); and there is a substantial **novelty check across overlapping-author submissions**, so keep
this paper clearly distinct from the separate HoTT/`hott-nesy` paper.

## Running on ibex (Slurm) — read before submitting
- **Use `uv` + a dedicated env, from `requirements.txt`.** Create the env ONCE in **home** (persists;
  `/ibex/user/zhapacfp/` scratch is purged periodically, taking any `.venv` there with it):
  `uv venv ~/hott-nesy-venv --python 3.10 && uv pip install --python ~/hott-nesy-venv/bin/python -r
  /ibex/user/zhapacfp/hott-nesy-learning/requirements.txt`. Point Slurm scripts at
  `~/hott-nesy-venv/bin/python`. Do NOT borrow another project's conda env (e.g. `~/miniforge3/envs/dgltn`
  belongs to a different project — used once as a stopgap, not the policy) and do NOT install into `/ibex`.
- **Reproducibility:** keep deps in `requirements.txt` (repo root); recreate the env from it, do not
  hand-install ad hoc.
- **Repo:** `git clone https://github.com/ferzcam/hott-nesy-learning.git` into `/ibex/user/zhapacfp/`
  (re-clone if scratch was purged); push from the laptop first, then `git pull` on ibex to sync.
- **`/tmp` is node-local** on ibex — a log written to `/tmp` on one login/compute node is invisible from
  another. Write logs to shared `/ibex/...` paths (or the repo's `runs_*/`), never `/tmp`.
- **Cap `--time` at 3h whenever possible.** Short jobs get scheduled faster (Slurm backfill), so prefer
  `#SBATCH --time=03:00:00` or less; split longer sweeps into shorter per-task array jobs rather than one
  long allocation. Don't request 4–5h if 3h fits.
- **Fan out with Slurm arrays.** One cell per array task: `sbatch method/scale_grid.slurm` (K x V x noise
  x method). Synthetic experiments (`scale_synth.py`) have no data dependency, so they are ideal for
  arrays. Check with `squeue -u zhapacfp`; task stdout in `method/slurm_logs/%A_%a.out`.

## Grounding external methods (MANDATORY)
Never implement, reproduce, or cite an external method or baseline from memory. Ground it on the primary
source: `git clone` the official repo into `~/Git/` and read the actual code, and/or read the paper
(fetch the PDF, extract the exact equations). Verify the reimplementation matches the source on every
axis that matters (objective, estimator form, baselines, hyperparameters), and record the source (repo +
file/function, or paper equation number) in the code and notes. A plausible-from-memory port is a silent
error: our first IndeCateR port optimized the WRONG objective (linear `E[r]` instead of NLL) and gave
misleading results until we read `ML-KULeuven/catlog` (cloned at `~/Git/catlog`) and fixed it.

## Don't re-tangle the directories
Canonical = this dir (`~/claude-projects/hott-nesy-learning/`). NOT the same as: `~/Git/hott-nesy-learning`
(laptop, non-git loose copy — redundant), or `~/claude-projects/hott-nesy` (a SEPARATE, submitted
NeSy-2026 HoTT paper — leave it intact).
