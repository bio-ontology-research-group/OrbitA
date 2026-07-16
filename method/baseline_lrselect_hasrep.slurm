#!/bin/bash
#SBATCH --job-name=lrsel_h
#SBATCH --array=0-2
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/ibex/user/zhapacfp/hott-nesy-learning/method/slurm_logs/lrselh_%A_%a.out
#SBATCH --error=/ibex/user/zhapacfp/hott-nesy-learning/method/slurm_logs/lrselh_%A_%a.out

# W2 stage 1: lr selection for RLOO / IndeCateR on has-a-repeat (K=16), so their reported and cost-matched
# numbers use their best lr. groupavg_rloo runs both methods and loops seeds internally. 3 array tasks (lr).

set -euo pipefail
REPO=/ibex/user/zhapacfp/hott-nesy-learning/method
PY=$HOME/hott-nesy-venv/bin/python

lrs=(1e-3 3e-4 1e-4)
lr=${lrs[${SLURM_ARRAY_TASK_ID}]}

echo "lr=$lr task=hasrep K=16 methods=rloo,indecater seeds=3"
cd "$REPO"
srun "$PY" groupavg_rloo.py --task hasrep --n 4 --V 10 --balanced \
  --methods rloo,indecater --K 16 --M 16 --seeds 3 --epochs 25 --lr "$lr" \
  --eval_every 1 --n_sets 8000 --outdir "runs_lrsel_hasrep/lr${lr}"
