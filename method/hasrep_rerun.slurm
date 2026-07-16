#!/bin/bash
#SBATCH --job-name=hr_rerun
#SBATCH --array=0-255%16
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/ibex/user/zhapacfp/hott-nesy-learning/method/slurm_logs/hrrerun_%A_%a.out
#SBATCH --error=/ibex/user/zhapacfp/hott-nesy-learning/method/slurm_logs/hrrerun_%A_%a.out

# Review round: has-a-repeat re-run at 1000 epochs + early stopping (patience 120), 16 seeds.
# Fixes the under-trained 25-epoch table (W5/Q2) and answers whether the baselines catch up at convergence.
# Baselines (rloo,indecater): lr grid {1e-3,3e-4,1e-4} x K{4,8,16,64} x seed{16} = 192  (best-lr picked post hoc).
# OrbitA (rloo_orbit): fixed lr 1e-3, M=16, K{4,8,16,64} x seed{16} = 64.  Total 256.

set -euo pipefail
REPO=/ibex/user/zhapacfp/hott-nesy-learning/method
PY=$HOME/hott-nesy-venv/bin/python
Ks=(4 8 16 64)
lrs=(1e-3 3e-4 1e-4)
id=${SLURM_ARRAY_TASK_ID}

if [ "$id" -lt 192 ]; then
  seed=$(( id % 16 )); K=${Ks[$(( (id / 16) % 4 ))]}; lr=${lrs[$(( (id / 64) % 3 ))]}
  methods="rloo,indecater"; OUT="runs_rerun_hasrep/base_lr${lr}_K${K}"
else
  j=$(( id - 192 )); seed=$(( j % 16 )); K=${Ks[$(( (j / 16) % 4 ))]}; lr=1e-3
  methods="rloo_orbit"; OUT="runs_rerun_hasrep/orbita_K${K}"
fi

echo "task_id=$id methods=$methods K=$K lr=$lr seed=$seed"
cd "$REPO"
srun "$PY" groupavg_rloo.py --task hasrep --n 4 --V 10 --balanced \
  --methods "$methods" --K "$K" --M 16 --seed "$seed" --lr "$lr" \
  --epochs 1000 --patience 120 --eval_every 1 --n_sets 8000 --outdir "$OUT"
