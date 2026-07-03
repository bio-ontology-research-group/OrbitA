#!/bin/bash
# beta-annealing anti-collapse sweep (start beta -> 0 linearly), split across both GPUs.
cd ~/Git/hott-nesy-learning/method || exit 1
rm -f /tmp/anneal_gpu0.flag /tmp/anneal_gpu1.flag /tmp/anneal_done.flag

run_combos () {
  local gpu=$1; local beta=$2
  for n in 4 5 6; do
    CUDA_VISIBLE_DEVICES=$gpu uv run python groupavg_rloo.py --n "$n" --epochs 12 --K 64 --M 32 \
      --seeds 10 --n_sets 30000 --balanced --beta "$beta" --anneal --methods rloo,rloo_orbit \
      > "/tmp/anneal_n${n}_b${beta}.log" 2>&1
  done
  touch "/tmp/anneal_gpu${gpu}.flag"
}

run_combos 0 0.1 &
run_combos 1 0.3 &
wait
touch /tmp/anneal_done.flag
