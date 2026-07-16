#!/bin/bash
# OrbitA M-sweep (justify M=16): {hasrep, conn} x K{8,16} x M{1,2,4,8,16,32,64}, 8 seeds/job.
# M=1 == vanilla RLOO (identity-only orbit). id -> M=Ms[id%7]; r=id/7; K=Ks[r%2]; task=tasks[r/2].
#SBATCH --job-name=msweep
#SBATCH --array=0-27%28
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
mkdir -p "$REPO/slurm_logs"
tasks=(hasrep conn); Ks=(8 16); Ms=(1 2 4 8 16 32 64)
id=$SLURM_ARRAY_TASK_ID
M=${Ms[$(( id % 7 ))]}; r=$(( id / 7 ))
K=${Ks[$(( r % 2 ))]}; task=${tasks[$(( r / 2 ))]}
echo "HOST $(hostname) TASK_ID $id -> task=$task K=$K M=$M"
cd "$REPO"
if [ "$task" = "hasrep" ]; then
  srun "$PY" groupavg_rloo.py --task hasrep --n 4 --balanced --methods rloo_orbit \
    --K "$K" --M "$M" --seeds 8 --epochs 30 --n_sets 8000 --outdir runs_msweep
else
  srun "$PY" graph_train.py --task conn --method orbit \
    --K "$K" --M "$M" --seeds 8 --epochs 300 --patience 80 --n_sets 8000 \
    --outdir "runs_msweep_conn/K${K}_M${M}"
fi
