#!/usr/bin/env bash
# Reproduce a SINGLE hyperparameter configuration per task end-to-end (env -> train -> metrics), and print
# label accuracy / escape fraction / concept accuracy up to relabeling, comparable to the corresponding cell
# of the paper tables. Each run saves a best-validation checkpoint (*_best.pt) and per-instance test
# predictions (*_preds.npz); metrics are computed FROM the saved *_preds.npz, never from stdout.
#
# The full paper tables are these same runs swept over the (task, V, K, M, method) grid x 16 seeds. To
# reproduce any other cell, change --V/--K/--M/--lr to that cell's values (see README "Hyperparameters")
# and re-run. A GPU is used automatically if available (CPU works, slower). SEEDS=1 for a quick smoke test.
set -euo pipefail
cd "$(dirname "$0")/method"

# 1. Environment ------------------------------------------------------------
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.10; fi
uv pip install --python .venv/bin/python -r ../requirements.txt          # torch 2.5.1; pick the CUDA index URL for your driver
SEEDS="${SEEDS:-16}"
run() { for s in $(seq 0 $((SEEDS-1))); do .venv/bin/python graph_train.py "$@" --seed "$s"; done; }

# 2. Connectivity V=8 (G = S_8): OrbitA vs the samplers at their headline budgets -----------
run --task conn --V 8 --m_edges 9 --method orbit     --K 16 --M 64 --lr 3e-4 --outdir runs_repro/connV8
run --task conn --V 8 --m_edges 9 --method rloo      --K 256       --lr 1e-4 --outdir runs_repro/connV8
run --task conn --V 8 --m_edges 9 --method indecater --K 64        --lr 1e-4 --outdir runs_repro/connV8

# 3. Globally-coupled reward: reachability within L=4 hops -----------------------------------
run --task reach --V 6 --m_edges 7 --L 4 --method orbit --K 64 --M 64 --lr 3e-4 --outdir runs_repro/reachL4

# 4. has-a-repeat (local task). NB groupavg_rloo defaults to epochs=6/patience=0 (smoke); the paper
#    protocol is 1000 epochs, patience-120 early stopping, n=4 -- pass them explicitly.
.venv/bin/python groupavg_rloo.py --task hasrep --V 10 --n 4 --balanced \
    --methods rloo,indecater,rloo_orbit --M 32 --K 8 --seeds "$SEEDS" --loss nll --epochs 1000 --patience 120

# 5. Metrics from the saved predictions ------------------------------------------------------
echo; echo "=== reproduced cells (compare to the paper tables) ==="
.venv/bin/python regen_tables.py "runs_repro/connV8/conn_orbit_K16_*_preds.npz"     8   # tab:vsweep V=8 OrbitA
.venv/bin/python regen_tables.py "runs_repro/connV8/conn_rloo_K256_*_preds.npz"     8   # tab:vsweep V=8 RLOO K256
.venv/bin/python regen_tables.py "runs_repro/connV8/conn_indecater_K64_*_preds.npz" 8   # tab:vsweep V=8 IndeCateR K64
.venv/bin/python regen_tables.py "runs_repro/reachL4/reach_orbit_K64_*_preds.npz"   6   # tab:reach L=4 OrbitA
echo "has-a-repeat concept accuracy: .venv/bin/python concept_acc.py"

echo; echo "To reproduce the full tables from a saved run archive, run: .venv/bin/python regen_tables.py"
