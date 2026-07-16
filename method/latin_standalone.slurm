#!/bin/bash
# Standalone visual-Latin-square: RLOO vs OrbitA (S_4, M=16 uniform), graded reward.
# method{rloo,orbita} x K{8,16,32} x seed{0..7} = 48 tasks.
# id -> seed=id%8 ; K=Ks[(id/8)%3] ; method=methods[(id/24)]
#SBATCH --job-name=latin_sa
#SBATCH --array=0-47%40
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/ibex/user/zhapacfp/hott-nesy-learning/method/slurm_logs/%A_%a.out
#SBATCH --error=/ibex/user/zhapacfp/hott-nesy-learning/method/slurm_logs/%A_%a.out

set -e
REPO=/ibex/user/zhapacfp/hott-nesy-learning/method
PY=$HOME/hott-nesy-venv/bin/python
export MNIST_ROOT=$HOME/mnist_data
OUT=$REPO/runs_latin
mkdir -p "$OUT" "$REPO/slurm_logs"

methods=(rloo orbita); Ks=(8 16 32)
id=$SLURM_ARRAY_TASK_ID
seed=$(( id % 8 )); r=$(( id / 8 ))
K=${Ks[$(( r % 3 ))]}; method=${methods[$(( r / 3 ))]}

echo "HOST $(hostname) TASK_ID $id -> method=$method K=$K seed=$seed"
cd "$REPO"
srun "$PY" latin_train.py --method "$method" --K "$K" --seed "$seed" \
  --epochs 1000 --n_sets 8000 --bs 128 --patience 120 --lr 1e-3 --outdir "$OUT"
