#!/bin/bash
#SBATCH --job-name=sgrid
#SBATCH --array=0-215
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm_logs/%A_%a.out
# Confirmation grid for the small-K orbit advantage: K x V x noise(incl 0) x method, 8 seeds/cell.
# 6 K x 3 V x 4 noise x 3 method = 216 array tasks (each runs --seeds 8). Synthetic -> no data dep.
cd /ibex/user/zhapacfp/hott-nesy-learning/method
mkdir -p slurm_logs
PY=~/miniforge3/envs/dgltn/bin/python  # persistent home env (do NOT install into /ibex scratch, it purges)
K=(2 3 4 8 16 64); V=(20 50 100); NZ=(0 0.5 1.0 2.0); MTH=(rloo indecater orbit)
i=$SLURM_ARRAY_TASK_ID
m=$(( i % 3 )); i=$(( i / 3 ))
nz=$(( i % 4 )); i=$(( i / 4 ))
v=$(( i % 3 )); i=$(( i / 3 ))
k=$(( i % 6 ))
echo "cell: method=${MTH[$m]} V=${V[$v]} K=${K[$k]} noise=${NZ[$nz]}"
$PY scale_synth.py --method ${MTH[$m]} --V ${V[$v]} --K ${K[$k]} --M 16 --n 4 --epochs 25 \
   --seeds 8 --noise ${NZ[$nz]} --n_sets 16000 --dim 48
