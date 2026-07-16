#!/bin/bash
#SBATCH --job-name=orb_M32
#SBATCH --array=0-127%16
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/ibex/user/zhapacfp/hott-nesy-learning/method/slurm_logs/orbM32_%A_%a.out
#SBATCH --error=/ibex/user/zhapacfp/hott-nesy-learning/method/slurm_logs/orbM32_%A_%a.out

# OrbitA at M=32 (the connectivity saturation plateau) on the graph tasks, for the per-task-M tab:graph.
# Canonical protocol: patience 120, up to 1000 epochs, 16 seeds. has-a-repeat stays M=16 (saturates there).
# task(2) x K(4) x seed(16) = 128. index -> (task, K, seed) via mixed-radix.

set -euo pipefail
REPO=/ibex/user/zhapacfp/hott-nesy-learning/method
PY=$HOME/hott-nesy-venv/bin/python

tasks=(conn col3)
Ks=(8 16 32 64)

id=${SLURM_ARRAY_TASK_ID}
seed=$(( id % 16 ))
K_idx=$(( (id / 16) % 4 ))
task_idx=$(( (id / 64) % 2 ))
task=${tasks[$task_idx]}
K=${Ks[$K_idx]}

echo "task_id=$id task=$task K=$K M=32 seed=$seed"

cd "$REPO"
srun "$PY" graph_train.py --task "$task" --method orbit \
  --K "$K" --M 32 --seed "$seed" \
  --epochs 1000 --patience 120 --loss nll --beta 0 \
  --n_sets 8000 --outdir "runs_graph_orbit_M32/${task}_K${K}"
