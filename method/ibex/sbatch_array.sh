#!/bin/bash
# Slurm ARRAY template for hott-nesy experiments on ibex (KAUST).
# One array task per line of a params file. Uses V100 or A100 (whichever is free).
#
# Usage:
#   1) write a params file, one experiment per line, e.g. params/mnlogic.txt:
#        --N 4 --epochs 12 --orbit_M 0  --seed 0
#        --N 4 --epochs 12 --orbit_M 16 --seed 0
#        ...
#   2) submit sized to the file:
#        cd /ibex/user/$USER/hott-nesy
#        sbatch --array=0-$(($(wc -l < params/mnlogic.txt)-1)) \
#               method_ibex/sbatch_array.sh \
#               params/mnlogic.txt \
#               expressive.experiments.mnist_op.phase3_diag
#   (arg1 = params file, arg2 = python -m module to run)
#
# out/err land in out/ and err/ under the workdir; each task also tees its own
# stdout to logs/<jobid>_<taskid>.log (hygiene: training log to a file).

#SBATCH -N 1
#SBATCH --partition=batch
#SBATCH -J hott-nesy
#SBATCH -o out/%x.%A_%a.out
#SBATCH -e err/%x.%A_%a.err
# Default walltime kept SHORT so Slurm backfill schedules us fast. has-repeat 12-epoch
# runs are ~20-30 min; override per-sweep on the sbatch line (e.g. --time=03:00:00) for
# heavier jobs like the addition control or large MNLogic configs.
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --constraint=[v100|a100]

set -euo pipefail
export PATH=$HOME/.local/bin:$PATH

PARAMS_FILE="${1:?arg1 = params file}"
MODULE="${2:?arg2 = python -m module}"

BASE=/ibex/user/$USER/hott-nesy
cd "$BASE/neurosymbolic-diffusion"

# pick this task's line (1-indexed) from the params file
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$BASE/$PARAMS_FILE")
LOG="$BASE/logs/${SLURM_JOB_NAME}.${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"

echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" | tee "$LOG"
echo "module=$MODULE  args=$LINE" | tee -a "$LOG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOG"

# shellcheck disable=SC2086
uv run python -u -m "$MODULE" $LINE 2>&1 | tee -a "$LOG"
