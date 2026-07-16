#!/bin/bash
#SBATCH --job-name=lrsel_g
#SBATCH --array=0-35%16
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/ibex/user/zhapacfp/hott-nesy-learning/method/slurm_logs/lrselg_%A_%a.out
#SBATCH --error=/ibex/user/zhapacfp/hott-nesy-learning/method/slurm_logs/lrselg_%A_%a.out

# W2 stage 1 (reviewer): learning-rate selection for the score-function BASELINES on the graph tasks, so
# their reported (and cost-matched) numbers use their best lr, not a single untuned 1e-3. Same protocol as
# the NeSyDM tuning. Select best-validation lr per (method, task); stage 2 then runs it across the K sweep
# incl. the cost-matched K in {128,256}. lr(3) x method(2) x task(2) x seed(3) at K=16 = 36.

set -euo pipefail
REPO=/ibex/user/zhapacfp/hott-nesy-learning/method
PY=$HOME/hott-nesy-venv/bin/python

lrs=(1e-3 3e-4 1e-4)
methods=(rloo indecater)
tasks=(conn col3)

id=${SLURM_ARRAY_TASK_ID}
seed=$(( id % 3 ))
lr_idx=$(( (id / 3) % 3 ))
m_idx=$(( (id / 9) % 2 ))
t_idx=$(( (id / 18) % 2 ))
lr=${lrs[$lr_idx]}; method=${methods[$m_idx]}; task=${tasks[$t_idx]}

echo "task_id=$id task=$task method=$method lr=$lr seed=$seed K=16"
cd "$REPO"
srun "$PY" graph_train.py --task "$task" --method "$method" \
  --K 16 --M 0 --seed "$seed" --lr "$lr" \
  --epochs 1000 --patience 120 --loss nll --beta 0 \
  --n_sets 8000 --outdir "runs_lrsel_graph/${task}_${method}_lr${lr}"
