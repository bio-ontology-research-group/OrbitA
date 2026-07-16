#!/bin/bash
# Standalone visual Latin-square n in {5,6}: RLOO vs OrbitA (S_n, M=16 uniform), graded reward.
# method{rloo,orbita} x n{5,6} x K{8,16,32} x seed{0..7} = 96 tasks.
#SBATCH --job-name=latin56_sa
#SBATCH --array=0-95%40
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
OUT=$REPO/runs_latin56
mkdir -p "$OUT" "$REPO/slurm_logs"
methods=(rloo orbita); ns=(5 6); Ks=(8 16 32)
id=$SLURM_ARRAY_TASK_ID
seed=$(( id % 8 )); r=$(( id / 8 ))
K=${Ks[$(( r % 3 ))]}; r2=$(( r / 3 ))
n=${ns[$(( r2 % 2 ))]}; method=${methods[$(( r2 / 2 ))]}
echo "HOST $(hostname) TASK_ID $id -> method=$method n=$n K=$K seed=$seed"
cd "$REPO"
srun "$PY" latin_train.py --n "$n" --method "$method" --K "$K" --seed "$seed" \
  --epochs 1000 --n_sets 8000 --bs 128 --patience 120 --lr 1e-3 --outdir "$OUT"
