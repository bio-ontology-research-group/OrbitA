#!/bin/bash
# Spectrum experiment: has-a-repeat, vary value support V (|G|=V!), n=4, 10 seeds.
# Per V collect: vanilla (rloo) cosine-to-exact + escape rate, orbit (rloo_orbit) escape rate.
# Predicts: as V grows, vanilla cosine drops and orbit-averaging's escape benefit grows.
cd ~/Git/hott-nesy-learning/method
PY=~/Git/hott-nesy-learning/.venv/bin/python
export MNIST_ROOT=~/.cache/hott-nesy/mnist
echo "SPECTRUM_START $(date)"
for V in 4 5 6 7 8 9 10; do
  echo "=== V=$V ==="
  CUDA_VISIBLE_DEVICES=0 $PY groupavg_rloo.py --n 4 --V $V --seeds 10 \
    --methods rloo,rloo_orbit --beta 0.01 --anneal --epochs 6 --K 64 --M 16 --balanced \
    2>&1 | grep -E "label-acc|out="
done
echo "SPECTRUM_DONE $(date)"
