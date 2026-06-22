# hott-nesy-learning

Exploratory follow-up to **hott-nesy**: bringing orbit-averaging from *inference-time*
awareness to *learning-time*. Where the paper symmetrizes a fixed posterior over the
knowledge's output-preserving group `G`, this repo asks whether `G`-invariance can be
**baked into the perception during training**, so the *raw* posterior is calibrated on
confusable orbits without any post-hoc averaging.

See `LEARNING_PLAN.md` for the full plan (Task 1 → gradient semiring → differentiable
circuit) and the conceptual framing.

## What's here

`method/rs_mixed.py` — the mixed-identifiability MNIST task (digits `{0..5}`, knowledge
`beta` merging `{1,2}` and `{3,4,5}`, so `G = Z/2 x S3`). On top of the paper's
baselines (base, inference-time orbit-average, BEARS) it adds a **factorized
hierarchical head** that realizes the discrete-base / continuous-fiber structure:

- a **shape** logit per label separates the orbits (across-orbit, supervised), and
- a **within-orbit** logit per digit places the concept inside its orbit (continuous),

so the digit posterior factorizes `p(d|x) = pi_{beta(d)}(x) * q_d(x)` and the label loss
sees only `pi`. Two new rows, both evaluated on the **raw** posterior (no `symmetrize`):

- `ours-fact arch` — `q` forced uniform on each fiber (`G`-invariance by construction);
- `ours-fact reg`  — `q` learned, pulled to uniform by a within-orbit KL consistency
  loss (`--orbit_lambda`).

Also adds `stab_size` / `hcard_action_groupoid` to compute the stabilizer orders and the
groupoid (homotopy) cardinality `sum 1/|Stab|` directly.

## Setup ([uv](https://docs.astral.sh/uv/))

```
cd method
uv venv
uv pip install torch torchvision numpy
```

MNIST auto-downloads to `~/.cache/hott-nesy/mnist` on first run (override `MNIST_ROOT`).

## Run

```
cd method
uv run rs_mixed.py --base_seeds 8 --bears_k 5 --epochs 4 --orbit_lambda 1.0 \
    --out results_mixed.json
```

A GPU is used automatically if present.
