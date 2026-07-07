#!/bin/bash
#SBATCH --job-name=graphent
#SBATCH --array=0-47
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm_logs/%A_%a.out
# Graph-connectivity entropy grid: 6 configs (orbit b0/b0.02/b0.1, rloo b0/b0.1, indecater b0) x 8 seeds.
# One (config, seed) per array task. max 1000 epochs + patience 120 (let late converters finish).
cd /ibex/user/zhapacfp/hott-nesy-learning/method
mkdir -p slurm_logs
export MNIST_ROOT=$HOME/mnist_data
PY=$HOME/hott-nesy-venv/bin/python
METHODS=(orbit orbit orbit rloo rloo indecater)
BETAS=(0 0.02 0.1 0 0.1 0)
i=$SLURM_ARRAY_TASK_ID
cfg=$(( i / 8 )); seed=$(( i % 8 ))
m=${METHODS[$cfg]}; b=${BETAS[$cfg]}
echo "cell: method=$m beta=$b seed=$seed"
$PY graph_train.py --method $m --beta $b --seed $seed --K 8 --epochs 1000 --patience 120 --loss nll
