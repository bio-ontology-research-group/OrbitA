#!/bin/bash
#SBATCH --job-name=msw_conn
#SBATCH --array=0-223%16
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/ibex/user/zhapacfp/hott-nesy-learning/method/slurm_logs/mswconn_%A_%a.out
#SBATCH --error=/ibex/user/zhapacfp/hott-nesy-learning/method/slurm_logs/mswconn_%A_%a.out

# Connectivity M-sweep at the CANONICAL graph protocol (patience 120, up to 1000 epochs, 16 seeds).
# Re-run of the earlier 8-seed/short (patience 80, cap 300) sweep that truncated. Confirms whether the
# escape fraction plateaus by M=16 on the hard task. orbit estimator, uniform orbit weights, beta=0.
# K(2) x M(7) x seed(16) = 224. index -> (K, M, seed) via mixed-radix.

set -euo pipefail
REPO=/ibex/user/zhapacfp/hott-nesy-learning/method
PY=$HOME/hott-nesy-venv/bin/python

Ks=(8 16)
Ms=(1 2 4 8 16 32 64)

id=${SLURM_ARRAY_TASK_ID}
seed=$(( id % 16 ))
M_idx=$(( (id / 16) % 7 ))
K_idx=$(( (id / 112) % 2 ))
K=${Ks[$K_idx]}
M=${Ms[$M_idx]}

echo "task_id=$id task=conn K=$K M=$M seed=$seed"

cd "$REPO"
srun "$PY" graph_train.py --task conn --method orbit \
  --K "$K" --M "$M" --seed "$seed" \
  --epochs 1000 --patience 120 --loss nll --beta 0 \
  --n_sets 8000 --outdir "runs_msweep_conn_canon/K${K}_M${M}"
