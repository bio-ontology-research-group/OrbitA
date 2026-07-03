#!/bin/bash
# CONTROL: does beta=0.01 fix VANILLA rloo too (is orbit necessary)? + orbit SCALING to n=7,8.
cd ~/Git/hott-nesy-learning/method || exit 1
rm -f /tmp/ctl_gpu0.flag /tmp/ctl_gpu1.flag /tmp/ctl_done.flag

( for n in 4 5 6; do    # vanilla control at b0.01 (same dirs, adds rloo_* files)
    CUDA_VISIBLE_DEVICES=0 uv run python groupavg_rloo.py --n "$n" --epochs 12 --K 64 --M 32 \
      --seeds 10 --n_sets 30000 --balanced --beta 0.01 --methods rloo \
      > "/tmp/ctl_vanilla_n${n}.log" 2>&1
  done; touch /tmp/ctl_gpu0.flag ) &

( for n in 7 8; do       # orbit scaling at b0.01
    CUDA_VISIBLE_DEVICES=1 uv run python groupavg_rloo.py --n "$n" --epochs 12 --K 64 --M 32 \
      --seeds 10 --n_sets 30000 --balanced --beta 0.01 --methods rloo_orbit \
      > "/tmp/ctl_orbit_n${n}.log" 2>&1
  done; touch /tmp/ctl_gpu1.flag ) &

wait
touch /tmp/ctl_done.flag
