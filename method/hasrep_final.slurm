#!/bin/bash
#SBATCH --job-name=hasrepF
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm_logs/%A_%a.out
# FINAL pass, has-a-repeat (reported config = mnist_grid.slurm, loss=nll only). K {4,8,16,64}; each
# array task runs all 3 methods (rloo, indecater, rloo_orbit) x 8 seeds -> 3*4*8 = 96 runs total.
# groupavg_rloo.py has NO single-seed flag (only --seeds) and NO patience, so seeds loop INTERNALLY
# and epochs are the reported 25 (not 1000/patience-120, which the script does not support).
# Predictions (concept_probs, pred_label, true_label, true_concepts) + _best.pt checkpoints save
# automatically in main() under runs_orbit/<tag>/preds/.
cd /ibex/user/zhapacfp/hott-nesy-learning/method
mkdir -p slurm_logs
export MNIST_ROOT=$HOME/mnist_data
PY=$HOME/hott-nesy-venv/bin/python           # dedicated env (torch + torchvision), per policy
Ks=(4 8 16 64)
i=$SLURM_ARRAY_TASK_ID
K=${Ks[$i]}
echo "cell: K=$K methods=rloo,indecater,rloo_orbit seeds=8 loss=nll"
$PY groupavg_rloo.py --n 4 --V 10 --seeds 8 --methods rloo,indecater,rloo_orbit --beta 0 \
   --epochs 25 --K $K --M 16 --balanced --task hasrep --lr 0.001 --eval_every 1 --loss nll
