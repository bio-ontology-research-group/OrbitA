# NeSyDM baseline (self-contained port)

The paper compares against **NeSyDM** (a masked discrete-diffusion neuro-symbolic learner) and against an
orbit-averaged variant of its score. This folder holds the minimal files to reproduce that port on top of
the *public* NeSyDM codebase, so the baseline is reproducible without any private fork.

Two files here are **modified copies** of public NeSyDM sources (`simple_nesy_diff.py`, `util.py` — the
orbit graft lives partly in `simple_nesy_diff.py`); the rest are new task/adapter files.

## Setup

1. Clone the published NeSyDM repository at the commit this port is based on:
   ```bash
   git clone https://github.com/HEmile/neurosymbolic-diffusion.git
   cd neurosymbolic-diffusion
   git checkout 0fa3dad0cb4b70a720061e3352c7aa62402f9ab9
   ```
2. Copy the files from this folder into place (overwriting the two base files):
   ```bash
   NESYDM=/path/to/orbita/nesydm
   cp $NESYDM/simple_nesy_diff.py expressive/methods/
   cp $NESYDM/util.py             expressive/
   cp $NESYDM/{has_repeat,orbit_nesydm,tasks_nesydm,phase3_diag,phase3_control_add}.py \
      expressive/experiments/mnist_op/
   ```
3. Install. Pin `torch==2.5.1` / `torchvision==0.20.1` (cu121 wheels), then `uv pip install -e .`.

## Reproduce

**has-a-repeat** — vanilla NeSyDM vs. orbit-averaged NeSyDM (the graft is toggled by `--orbit_M`):
```bash
python -m expressive.experiments.mnist_op.orbit_nesydm --N 4 --orbit_M 0    # vanilla NeSyDM
python -m expressive.experiments.mnist_op.orbit_nesydm --N 4 --orbit_M 16   # + orbit averaging of the score
```

**graph tasks** (connectivity, 3-colorability):
```bash
python -m expressive.experiments.mnist_op.tasks_nesydm --task conn --K 16 --lr 1e-3
```

Per-epoch logs and per-instance predictions land in `runs_orbit_nesydm/`; metrics are computed from the
saved predictions. Use the paper's protocol (16 seeds, the entropy-weight grid) for the exact configuration.

## Files

| file | role |
| --- | --- |
| `orbit_nesydm.py` | NeSyDM on has-a-repeat, optional orbit-averaging of the score (`--orbit_M`) |
| `tasks_nesydm.py` | NeSyDM adapter for the graph tasks (connectivity, 3-colorability, ...) |
| `has_repeat.py` | the has-a-repeat task/problem for NeSyDM |
| `phase3_diag.py`, `phase3_control_add.py` | diagnostics and the orbit-graft-on-NeSyDM control |
| `simple_nesy_diff.py`, `util.py` | modified copies of public NeSyDM sources (hold the orbit graft) |
