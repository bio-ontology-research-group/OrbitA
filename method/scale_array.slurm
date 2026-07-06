#!/bin/bash
#SBATCH --job-name=scale
#SBATCH --array=0-53
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm_logs/%A_%a.out
# Slurm array for the scale/noise sweep (scale_synth is SYNTHETIC -> no data dependency -> pure fan-out).
# One (method, noise, seed) cell per array task. 3 methods x 6 noises x 3 seeds = 54 cells (array 0-53).
# Re-provision first (see ibex_setup notes): clone repo to /ibex/user/zhapacfp/hott-nesy-learning + uv env.
cd /ibex/user/zhapacfp/hott-nesy-learning/method
PY=/ibex/user/zhapacfp/hott-nesy-learning/.venv/bin/python
mkdir -p slurm_logs
METHODS=(rloo indecater orbit); NOISES=(0.25 0.5 1.0 1.5 2.0 3.0); SEEDS=(0 1 2)
i=$SLURM_ARRAY_TASK_ID
s=$(( i % 3 )); i=$(( i / 3 ))
nz=$(( i % 6 )); i=$(( i / 6 ))
m=$(( i % 3 ))
echo "cell: method=${METHODS[$m]} noise=${NOISES[$nz]} seed=${SEEDS[$s]}"
$PY scale_synth.py --method ${METHODS[$m]} --V 50 --n 4 --epochs 25 --seed ${SEEDS[$s]} \
   --noise ${NOISES[$nz]} --n_sets 16000 --dim 48
