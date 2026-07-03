#!/bin/bash
# Entropy anti-collapse sweep, split across both workstation GPUs.
cd ~/Git/hott-nesy-learning/method || exit 1
rm -f /tmp/ent_gpu0.flag /tmp/ent_gpu1.flag /tmp/ent_done.flag

run_combos () {
  local gpu=$1; shift
  for c in "$@"; do
    set -- $c; n=$1; b=$2
    CUDA_VISIBLE_DEVICES=$gpu uv run python groupavg_rloo.py --n "$n" --epochs 12 --K 64 --M 32 \
      --seeds 10 --n_sets 30000 --balanced --beta "$b" --methods rloo,rloo_orbit \
      > "/tmp/ent_n${n}_b${b}.log" 2>&1
  done
  touch "/tmp/ent_gpu${gpu}.flag"
}

run_combos 0 "4 0.03" "4 0.1" "4 0.3" "5 0.03" "5 0.1" &
run_combos 1 "5 0.3" "6 0.03" "6 0.1" "6 0.3" &
wait
touch /tmp/ent_done.flag
