#!/bin/bash
# Symmetry-size sweep: vary value support V (|G|=V!) at fixed n=4, beta=0.01. Collapse-rate vs V.
# V=10 already exists (n4_K64_M32_bal_b0.01); run V in {4,5,6,7,8}.
cd ~/Git/hott-nesy-learning/method || exit 1
rm -f /tmp/vs_gpu0.flag /tmp/vs_gpu1.flag /tmp/vs_done.flag

run_combos () {
  local gpu=$1; shift
  for V in "$@"; do
    CUDA_VISIBLE_DEVICES=$gpu uv run python groupavg_rloo.py --n 4 --V "$V" --epochs 12 --K 64 --M 32 \
      --seeds 10 --n_sets 30000 --balanced --beta 0.01 --methods rloo,rloo_orbit \
      > "/tmp/vs_V${V}.log" 2>&1
  done
  touch "/tmp/vs_gpu${gpu}.flag"
}

run_combos 0 4 5 6 &
run_combos 1 7 8 &
wait
touch /tmp/vs_done.flag
