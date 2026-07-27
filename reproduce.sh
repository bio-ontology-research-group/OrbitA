#!/usr/bin/env bash
# End-to-end driver for the OrbitA headline experiments. Each run saves a best-validation checkpoint
# (*_best.pt) and per-instance test predictions (*_preds.npz) plus a per-epoch log under method/; compute
# metrics from the saved *_preds.npz. A GPU is used automatically if available (CPU works, slower).
set -euo pipefail
cd "$(dirname "$0")/method"

# 1. Environment ------------------------------------------------------------
uv venv --python 3.10
# torch must match your CUDA driver; cu121 works for driver CUDA >= 12.1. Pick the matching index URL
# from https://pytorch.org for a different driver.
uv pip install -r ../requirements.txt

SEEDS="${SEEDS:-16}"   # override with SEEDS=3 for a quick smoke run

# 2. has-a-repeat (G = S_10, local task) ------------------------------------
# NB: groupavg_rloo.py defaults to epochs=6, patience=0 (off) for quick smoke; the paper protocol is
# 1000 epochs with patience-120 early stopping, n=4 digits. Pass them explicitly so this reproduces.
uv run groupavg_rloo.py --task hasrep --V 10 --n 4 --balanced \
    --methods rloo,indecater,rloo_orbit --K 8 --seeds "$SEEDS" --loss nll \
    --epochs 1000 --patience 120

# 3. Symmetry-size sweep on connectivity (G = S_V, |G| = V!) -----------------
for V in 6 8 10; do
  M=$([ "$V" -eq 6 ] && echo 32 || echo 64)
  for s in $(seq 0 $((SEEDS-1))); do
    uv run graph_train.py --task conn --V "$V" --method orbit --K 16 --M "$M" --seed "$s"
    uv run graph_train.py --task conn --V "$V" --method rloo  --K 256          --seed "$s"
  done
done

# 4. Globally-coupled reward + boundary tasks -------------------------------
for s in $(seq 0 $((SEEDS-1))); do
  uv run graph_train.py --task reach --V 6 --L 4 --method orbit --K 64 --M 64 --seed "$s"
  uv run graph_train.py --task col3  --V 6        --method orbit --K 32 --M 64 --seed "$s"
done

# 5. Symmetry-isolation control (A-terminal connectivity, G = S_A x S_{V-A}) --
for A in 5 7 9 10; do
  for s in $(seq 0 $((SEEDS-1))); do
    uv run graph_train.py --task connsub --V 10 --A "$A" --method orbit --K 64 --M 64 --seed "$s"
  done
done

# 6. Aggregate saved predictions into the tables ----------------------------
# tab:vsweep / tab:reach (mean, SD, escape fraction) and the concept-accuracy table are computed FROM the
# saved *_preds.npz, never from stdout. regen_tables.py reads the run dirs by an explicit provenance map.
uv run regen_tables.py    # -> tab:vsweep, tab:reach (label accuracy + escape fraction)
uv run concept_acc.py     # -> concept accuracy up to relabeling (tab:concept)

echo
echo "Done. This single-machine driver runs a representative subset. For the FULL grid behind the paper"
echo "tables (all K in {8..256}, all methods, all tasks x 16 seeds), submit the Slurm arrays in method/"
echo "(stage2_graph.slurm etc.) on a cluster, then re-run regen_tables.py / concept_acc.py to aggregate."
