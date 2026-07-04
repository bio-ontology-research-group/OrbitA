# Running hott-nesy experiments on ibex (KAUST Slurm)

Set up 2026-07 for the heavy sweeps (MNLogic external-validity, seed×config grids) that don't fit the
2-GPU workstation. Interactive dev + smoke tests stay on the **workstation**; ibex is for **throughput**
(Slurm array jobs across many V100/A100 GPUs).

## Layout on ibex
Everything lives under **`/ibex/user/zhapacfp/hott-nesy/`** (the user's ibex workdir):
```
hott-nesy/
  neurosymbolic-diffusion/   # ferzcam fork, branch `orbit-averaging` (the NeSyDM graft)
  hott-nesy-learning/        # our repo (orbit-RLOO code, this ibex/ dir)
  rsbench-code/              # RSBench (rssgen, rsscount, rsseval) for MNLogic
  params/                    # per-sweep params files (one experiment per line)
  out/ err/ logs/            # Slurm stdout/stderr + per-task training logs
```

## Environment
`gh` is installed at `~/.local/bin/gh` and authed as `ferzcam` (git push/pull works). The Python env is
a **uv** venv in `neurosymbolic-diffusion/` (`uv sync`); run experiments with `uv run python -m ...`.
CUDA comes from the torch wheel; verify on a GPU node (not the login node):
```
srun --partition=batch --gres=gpu:1 --constraint=[v100|a100] --time=00:10:00 --pty \
     bash -lc 'cd /ibex/user/$USER/hott-nesy/neurosymbolic-diffusion && uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"'
```

## Submitting a sweep
1. Write a params file — one experiment (its CLI args) per line:
   ```
   # params/phase3.txt
   --N 4 --epochs 12 --orbit_M 0
   --N 4 --epochs 12 --orbit_M 16
   ```
2. Submit an array sized to the file (arg1 = params file, arg2 = python module):
   ```
   cd /ibex/user/$USER/hott-nesy
   sbatch --array=0-$(($(wc -l < params/phase3.txt)-1)) \
          hott-nesy-learning/method/ibex/sbatch_array.sh \
          params/phase3.txt \
          expressive.experiments.mnist_op.phase3_diag
   ```
   Each array task runs one line on one GPU; V100 or A100, whichever is free
   (`--constraint=[v100|a100]`). Logs: `out/`, `err/`, and a per-task `logs/*.log`.

## Notes
- Keep raw per-instance predictions + training logs on disk (hygiene rule) — the experiment scripts
  already write to `runs_*/`; those dirs are gitignored in the fork.
- Default resources: 8 GPU-hours, 64G RAM, 8 CPUs. Tune `--time`/`--mem` per sweep.
- MNLogic still needs its adapter built + smoke-tested on the workstation before the ibex array (see
  `notes/MNLOGIC_PLAN.md`).
