#!/bin/bash
#SBATCH --job-name=graphC3
#SBATCH --array=0-95
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm_logs/%A_%a.out
# Graph-connectivity 3-colorability K-sweep: methods {orbit,rloo,indecater} x K {8,16,32,64} x 8 seeds. beta=0, early stop.
cd /ibex/user/zhapacfp/hott-nesy-learning/method
mkdir -p slurm_logs
export MNIST_ROOT=$HOME/mnist_data
PY=$HOME/hott-nesy-venv/bin/python
METHODS=(orbit rloo indecater); Ks=(8 16 32 64)
i=$SLURM_ARRAY_TASK_ID
seed=$(( i % 8 )); k=$(( (i / 8) % 4 )); mth=$(( i / 32 ))
m=${METHODS[$mth]}; K=${Ks[$k]}
echo "cell: method=$m K=$K seed=$seed"
$PY graph_train.py --task col3 --method $m --K $K --M 16 --beta 0 --seed $seed --epochs 1000 --patience 120 --loss nll
