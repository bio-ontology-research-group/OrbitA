# External-validity plan — RSBench MNISTLogic (MNLogic)

*Scope-A external benchmark (C1: collapse-rate grows with |G|). Scoped 2026-07-03. RSBench cloned on
workstation at `~/Git/rsbench-code/` (rssgen = task/data generation, rsscount = countrss for |G|,
rsseval = training/eval harness).*

## Why MNLogic fits (and MNAdd does not)
MNISTLogic's label is a **logic formula (XOR / CNF) over MNIST-digit bits** — invariant under a
value-relabeling / bit-symmetry group, so it is `S_V`-compatible: exactly the symmetric-reward
setting our orbit-averaging addresses. MNAdd's label is a SUM, invariant only under a
sum-preserving group (not `S_V`), so orbit-averaging over `S_V` does not apply — MNAdd is NOT the fit.

## Generation (rssgen)
`cd ~/Git/rsbench-code/rssgen && python -m rssgen examples_config/xor.yml xor <OUT>` generates
MNISTLogic. The `xor.yml` config controls #bits / formula → this is the knob that sets the number of
reasoning-shortcut solutions (our |G| axis). Generate a small ladder of configs with increasing
symmetry.

## Quantifying |G| (rsscount = countrss)
`rsscount/gen-rss-count.py` + `count-amc.py` do (weighted) model counting of the CNF to count RS
solutions. Run per config → this is the x-axis (|G|) for the collapse-rate figure, replacing our
synthetic `V!` proxy with RSBench's own formal count. This is the key external-validity move: same
figure (escape-rate vs |G|), independent benchmark + independent |G| metric.

## Experiment
For each config on the ladder: train **vanilla RLOO vs orbit-averaged RLOO** (our `groupavg_rloo.py`
method, adapted to the MNISTLogic data loader) over N seeds; measure escape/collapse rate; plot vs
countrss |G|. Expect: vanilla collapse-rate rises with |G|, orbit stays reliable — reproducing the
Stage-1 figure on an established benchmark.

## Build steps (not yet done)
1. Generate a 3–4 point config ladder (xor.yml variants) + run countrss on each → |G| values.
2. Write a thin adapter: RSBench MNISTLogic images/labels -> the tensor format `groupavg_rloo.py`
   expects (or port the orbit-averaged `rloo_loss` into rsseval's training loop).
3. Run vanilla vs orbit, N seeds, per config; save per-instance preds + logs (hygiene).
4. Compute escape-rate; make the escape-rate-vs-|G| plot. Add as the external-validity result to C1.

## Open question for FZ
Adapter direction: (a) bring MNISTLogic data INTO our `groupavg_rloo.py` harness (keeps our clean
orbit implementation; more data-plumbing), or (b) graft orbit-averaged `rloo_loss` INTO rsseval's
trainer (uses RSBench's official pipeline; more faithful to the benchmark). (b) is more convincing
for reviewers; (a) is faster to stand up.
