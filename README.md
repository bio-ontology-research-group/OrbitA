# OrbitA: orbit-averaged gradients for neuro-symbolic learning under reward symmetry

Sampling-based neuro-symbolic learners (RLOO, IndeCateR, NeSyDM) estimate the label-likelihood gradient by
sampling latent concepts and scoring them with a REINFORCE estimator. When the label is invariant under a
group `G` that relabels the concept values (a reasoning shortcut), the sampled score carries a
reward-irrelevant component that plain sampling can only average away with more samples. **OrbitA**
Rao-Blackwellizes the score by averaging it over `G`. Because the reward is constant on each orbit, this
costs no extra program evaluations (Proposition 4), so the advantage widens as the symmetry group grows and
as the reward couples the concepts more globally.

This repository contains the estimator, the experiment code, and the Lean 4 proofs of the four propositions.

## Layout

```
method/          experiment code
  groupavg_rloo.py   OrbitA + RLOO + IndeCateR on has-a-repeat (S_V value relabeling)
  graph_train.py     the graph tasks: connectivity, reachability, k-colorability, A-terminal connectivity
  concept_acc.py     concept accuracy up to relabeling (Hungarian match on the confusion matrix) -> tab:concept
  regen_tables.py    reproduces tab:vsweep / tab:reach (mean, SD, escape fraction) from saved predictions
  *.slurm            Slurm arrays that generate the full run grid on a cluster (all K, methods, tasks x 16 seeds)
lean/            Lean 4 + Mathlib proofs
  OrbitRB.lean       Propositions 1-3 (unbiasedness, variance reduction, MSE)
  OrbitCost.lean     Proposition 4 (reward-evaluation cost independent of M)
requirements.txt / pyproject.toml / uv.lock   pinned environment
reproduce.sh     end-to-end driver for the headline experiments
```

We reproduce the NeSyDM baseline from the public NeSyDM codebase plus a thin task adapter and the
orbit-averaging addition; the minimal files and instructions are in `nesydm/` (see `nesydm/README.md`).

## Setup

Uses [`uv`](https://docs.astral.sh/uv/) with a pinned `requirements.txt`.

```bash
uv venv --python 3.10
uv pip install -r requirements.txt          # torch 2.5.1; pick the CUDA index URL for your driver
```

The code uses a GPU automatically if available (CPU works, slower). MNIST auto-downloads on first run to
`~/.cache/orbita/mnist`.

## Reproducing the experiments

Every run saves a best-validation checkpoint (`*_best.pt`) and per-instance test predictions
(`*_preds.npz` with `concept_probs, pred_label, true_label, true_concepts`) plus a per-epoch log. Compute
metrics from the saved `*_preds.npz`, not from stdout.

**has-a-repeat** (`G = S_10`, the local/tractable-ceiling task):

```bash
# NB: groupavg_rloo.py defaults to epochs=6, patience=0 (smoke); pass the paper protocol explicitly.
python method/groupavg_rloo.py --task hasrep --V 10 --n 4 --balanced \
    --methods rloo,indecater,rloo_orbit --K 8 --seeds 16 --loss nll --epochs 1000 --patience 120
```

**Symmetry-size sweep** on connectivity (`G = S_V`, vary `V` to grow `|G| = V!`):

```bash
for V in 6 8 10; do
  python method/graph_train.py --task conn --V $V --method orbit --K 16 --M 32 --seed 0
  python method/graph_train.py --task conn --V $V --method rloo  --K 256 --seed 0
done
```

**Globally-coupled reward** (reachability within `L` hops) and the **boundary tasks**:

```bash
python method/graph_train.py --task reach --V 6 --L 4 --method orbit --K 64 --M 64 --seed 0
python method/graph_train.py --task col3  --V 6        --method orbit --K 32 --M 64 --seed 0
python method/graph_train.py --task bip   --V 6        --method orbit --K 32 --M 32 --seed 0
```

**Symmetry-isolation control** (`A`-terminal connectivity at fixed `V = 10`, `G = S_A x S_{V-A}`):

```bash
python method/graph_train.py --task connsub --V 10 --A 7 --method orbit --K 64 --M 64 --seed 0
```

`--method` is one of `rloo`, `indecater`, `orbit` (OrbitA). `--M` is the number of orbit relabelings
(`0` for the baselines). `method/concept_acc.py` computes concept accuracy up to relabeling over the
saved predictions.

### Reproducing each table

Aggregate metrics from the saved `*_preds.npz` (all paths relative to `method/`):

| paper table / figure | what | how to reproduce |
| --- | --- | --- |
| `tab:vsweep`, `tab:reach` | mean, SD, escape fraction per (task, method, K) | `regen_tables.py` |
| `tab:concept` | concept accuracy up to relabeling | `concept_acc.py` |
| `tab:ham`, `tab:hamtime` | Hamiltonicity accuracy + per-world solver timing | `compute_ham_table.py`, `ham_timing.py` |
| `tab:cost` | per-epoch wall-clock + peak memory | read `ep_time`/`peak_mb` from `graph_train.py` logs |
| `fig:varratio` | within-orbit variance vs. perception sharpness | `orbit_varratio.py`, `plot_varratio.py` |
| `fig:biasM` | finite-M SNIS bias vs. the exact orbit average | `orbit_biasM.py`, `plot_biasM.py` |
| `tab:ess` | effective sample size (init vs. converged) | `ess_realmodel.py` |
| `fig:msweep` | escape fraction vs. number of orbit samples M | `plot_msweep.py` (over an M-sweep of `graph_train`/`groupavg_rloo`) |
| `tab:dpl` | DeepProbLog exact-WMC baseline | `dpl/dpl_hasrepeat.py` |
| `tab:bound` | boundary tasks (3-colorability, bipartiteness) | `graph_train.py --task col3/bip` |
| `tab:negctl` | negative controls (synthetic has-a-repeat, Kandinsky, Visual Sudoku) | `scale_synth.py`, `kand_train.py`, `sudoku_train.py` (*) |
| external null | RSBench MNLogic | `mnlogic_train.py` (*) |
| NeSyDM baseline | n/a | `nesydm/README.md` |

`regen_tables.py` holds an explicit provenance map (which run directory backs which cell), so its numbers
and the escape metric are traceable and internally consistent. Run it with no arguments to reproduce the
full `tab:vsweep`/`tab:reach` from a saved run archive, or `python regen_tables.py "<glob>" <V>` to
aggregate a single config's `*_preds.npz` (label accuracy, escape fraction, concept accuracy).

(*) The Kandinsky, Visual Sudoku, and RSBench tasks need their benchmark data (from the respective public
releases); set the data path in each script's header.

**One protocol, one config at a time.** Every run shares the same protocol (1000 epochs, patience-120 early
stopping, 16 seeds); the tables are this protocol swept over `(task, V, K, M, method)`. `./reproduce.sh`
reproduces one representative config per task end to end and prints its metrics (use `SEEDS=1` for a smoke
run); to reproduce any other cell, set `--V/--K/--M/--lr` to that cell's values (see **Hyperparameters**).

## Lean 4 proofs

The Lean development machine-checks the four propositions over the exact rationals, `sorry`-free.

```bash
cd lean && lake exe cache get && lake build
```

`OrbitRB.lean` proves unbiasedness, the exact variance-reduction equality, and the mean-squared-error bound;
`OrbitCost.lean` proves the reward-evaluation-cost bound (cost `<= K`, independent of `M`). The proofs
concern the exact orbit average; the deployed estimator is the self-normalized `M`-sample form.

## Hyperparameters

One protocol for all runs; the sample budget `K` is the only swept axis. Perception is a small CNN
(`Conv(1->16), Conv(16->32), Linear(->64), Linear(64->V)`, ~106K params). Adam, learning rate tuned per
method, batch size 128, up to 1000 epochs with early stopping (patience 120), 16 seeds, NLL
control-variate objective (`--loss nll`, grounded on IndeCateR/catlog). OrbitA uses `M in {16,32,64}`
(tuned per task by an inexpensive `M`-sweep, since the program-evaluation cost is independent of `M`).
