#!/bin/bash
# Small fixed-beta sweep (0.01, 0.02) for orbit-RLOO — does smaller beta fix n=6 while keeping n=4,5?
cd ~/Git/hott-nesy-learning/method || exit 1
rm -f /tmp/sb_gpu0.flag /tmp/sb_gpu1.flag /tmp/sb_done.flag

run_combos () {
  local gpu=$1; local beta=$2
  for n in 4 5 6; do
    CUDA_VISIBLE_DEVICES=$gpu uv run python groupavg_rloo.py --n "$n" --epochs 12 --K 64 --M 32 \
      --seeds 10 --n_sets 30000 --balanced --beta "$beta" --methods rloo_orbit \
      > "/tmp/sb_n${n}_b${beta}.log" 2>&1
  done
  touch "/tmp/sb_gpu${gpu}.flag"
}

run_combos 0 0.01 &
run_combos 1 0.02 &
wait
touch /tmp/sb_done.flag
