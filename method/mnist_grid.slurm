#!/bin/bash
#SBATCH --job-name=mngrid
#SBATCH --array=0-9
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm_logs/%A_%a.out
# MNIST has-a-repeat small-K grid: loss {nll,linear} x K {2,4,8,16,64}; each cell runs all 3 methods
# (rloo, indecater, rloo_orbit) x 8 seeds. beta=0 (isolate estimator), best-over-training. 10 array tasks.
cd /ibex/user/zhapacfp/hott-nesy-learning/method
mkdir -p slurm_logs
export MNIST_ROOT=$HOME/mnist_data
PY=$HOME/hott-nesy-venv/bin/python           # dedicated env (torch + torchvision), per policy
LOSSES=(nll linear); Ks=(2 4 8 16 64)
i=$SLURM_ARRAY_TASK_ID
k=$(( i % 5 )); l=$(( i / 5 ))
echo "cell: loss=${LOSSES[$l]} K=${Ks[$k]}"
$PY groupavg_rloo.py --n 4 --V 10 --seeds 8 --methods rloo,indecater,rloo_orbit --beta 0 \
   --epochs 25 --K ${Ks[$k]} --M 16 --balanced --task hasrep --lr 0.001 --eval_every 3 --loss ${LOSSES[$l]}
