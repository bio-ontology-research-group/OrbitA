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
  export_splits.py   generate task splits and checksum manifests
lean/            Lean 4 + Mathlib proofs
  OrbitRB.lean       Propositions 1-3 (unbiasedness, variance reduction, MSE)
  OrbitCost.lean     Proposition 4 (reward-evaluation cost independent of M)
requirements.txt / pyproject.toml / uv.lock   environment specifications
reproduce.sh     end-to-end driver for the headline experiments
```

We reproduce the NeSyDM baseline from the public NeSyDM codebase plus a thin task adapter and the
orbit-averaging addition; the minimal files and instructions are in `nesydm/` (see `nesydm/README.md`).

## Release and permissions

The [data appendix](DATASETS.md) gives split recipes, checksums, attribution and licensing.
Original OrbitA code uses [BSD 3-Clause](LICENSE). Original data contributions use CC BY 4.0.
Third-party datasets and upstream NeSyDM files retain their own terms.
See the [extended paper](https://arxiv.org/abs/2612.16741) for Algorithm 1 and Table A1.

## From the paper to the implementation

Algorithm 1 in Appendix F describes the NLL update in `method/groupavg_rloo.py`.

| Algorithm lines | Implementation | What to check |
| --- | --- | --- |
| 1–2, 5–6 | `probs`, `sample_worlds`, `rloo_loss` | Only the K original samples are evaluated by the program. |
| 3, 8 | `_score` | The shared pool starts with the identity. M=1 recovers plain RLOO, selected directly by M=0 in code. |
| 9–12 | `world_logq_multi`, `_score` | Sum over concept slots and normalize over relabelings. The weights are detached. |
| 14–18 | `rloo_loss` | Center the rewards, divide by K−1 and differentiate the surrogate through the score. |

For Appendix C, `method/kand_train.py` permutes colors and shapes separately.
The NeSyDM graft in `nesydm/simple_nesy_diff.py` replaces only the score.
Its uniform option differs from the belief weights in Algorithm 1.
For Appendix D, compare `studies/combinations/pilot/hybrid.py` (joint orbit weights)
with `studies/combinations/pilot/additive_hybrid/estimator.py` (equal loss weights).
For Appendix H, `method/orbit_biasM.py` compares sampled and enumerated scores.

## Setup

Uses [`uv`](https://docs.astral.sh/uv/) with a version-constrained `requirements.txt`.

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt          # torch 2.5.1; pick the CUDA index URL for your driver
```

The main trainers use a GPU automatically if available (CPU works, slower). MNIST auto-downloads on first run to
`~/.cache/orbita/mnist`.

## Reproducing the experiments

Each main graph run saves a best-validation checkpoint (`*_best.pt`) and per-instance test predictions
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
for spec in 6:7:32:1e-3 8:9:64:3e-4 10:12:64:3e-4; do
  IFS=: read -r V edges M lr <<< "$spec"
  python method/graph_train.py --task conn --V "$V" --m_edges "$edges" --method orbit --K 16 --M "$M" --lr "$lr" --seed 0 --outdir "runs/conn$V"
done
```

**Globally-coupled reward** (reachability within `L` hops) and the **boundary tasks**:

```bash
python method/graph_train.py --task reach --V 6 --L 4 --lr 3e-4 --method orbit --K 64 --M 64 --seed 0
python method/graph_train.py --task col3 --lr 3e-4 --V 6        --method orbit --K 32 --M 64 --seed 0
python method/graph_train.py --task bip --lr 3e-4 --V 6        --method orbit --K 32 --M 32 --seed 0
```

**Symmetry-isolation control** (`A`-terminal connectivity at fixed `V = 10`, `G = S_A x S_{V-A}`):

```bash
python method/graph_train.py --task connsub --V 10 --m_edges 12 --lr 3e-4 --A 7 --method orbit --K 64 --M 64 --seed 0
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

(*) The [data appendix](DATASETS.md) covers external inputs and generated controls.

## Reproduction commands

Use separate output directories for each configuration. Several filenames omit the learning rate or M.
The graph, repeat, synthetic, Sudoku and Kandinsky trainers write JSON configuration files alongside
their epoch logs. Collect new runs with `python method/tuning_history.py runs > history.jsonl`.
This exports logged validation values and selection rules. It cannot recover unrecorded historical trials.
For the graph search at K=16, use learning rates 0.001, 0.0003, 0.0001 and cross these with M=16,32,64 for OrbitA.
The post-hoc M sweep is a sensitivity analysis. See appendix A for seed budgets and exceptions.

```bash
python method/scale_synth.py --V 20 --n 4 --K 16 --M 16 --dim 48 --n_sets 16000 --epochs 25 --noise 0.5 --seeds 8
python method/sudoku_train.py --K 8 --M 16 --seeds 3 --epochs 30
python method/kand_train.py --K 16 --M 16 --seeds 2 --epochs 25
python method/fisher.py 16 10
```

Use the Fisher command with each pair of escape counts in appendix Table A2.
The last example is the unadjusted two-sided test for 16 versus 10 escapes out of 16.

For the CUDA combination study, run the controls before the additive model, which checks data and code equality.

```bash
pilot=studies/combinations/pilot
for task in connsub reach; do
  for seed in 0 1 2; do
    for method in indecater orbit hybrid; do
      python "$pilot/train_more.py" --task "$task" --seed "$seed" --method "$method" --output "$pilot/runs_more"
    done
    python "$pilot/additive_hybrid/train.py" --task "$task" --seed "$seed" --method additive --output "$pilot/additive_hybrid/runs"
  done
done
python "$pilot/summarize.py"
```

For the CUDA shift study, put fresh connectivity runs under studies/shifts/checkpoints in separate directories.
Keep each JSON configuration, best checkpoint and prediction NPZ together. For the full summary use
V=6 and 10, seeds 0 through 15, OrbitA at K=16 and both baselines at K=16 and 256.
Use the edge counts, rates and M from Table A1. The scripts verify clean predictions before scoring shifts.
The original training archives and third-party datasets are separate inputs.

```bash
python studies/shifts/index_runs.py
python studies/shifts/evaluate.py
python studies/shifts/structure/evaluate_structure.py
python studies/shifts/structure/summarize.py
```

## Lean 4 proofs

The Lean development machine-checks the four propositions over the exact rationals, `sorry`-free.

```bash
cd lean && lake exe cache get && lake build
```

`OrbitRB.lean` proves unbiasedness, the exact variance-reduction equality, and the mean-squared-error bound;
`OrbitCost.lean` proves the reward-evaluation-cost bound (cost `<= K`, independent of `M`). The proofs
concern the exact orbit average; the deployed estimator is the self-normalized `M`-sample form.

OrbitEscapeTraining.lean covers the equality-model theorem and OrbitConcentration.lean covers the finite-M bound.

## Hyperparameters

For the main graph experiments, perception is a small CNN
(`Conv(1->16), Conv(16->32), Linear(->64), Linear(64->V)`, ~106K params). Adam, learning rate tuned per
method, batch size 128, up to 1000 epochs with early stopping (patience 120), 16 seeds, NLL
control-variate objective (`--loss nll`, grounded on IndeCateR/catlog). OrbitA uses `M in {16,32,64}`
in the joint learning-rate search.
