# hott-nesy-learning

Exploratory follow-up to **hott-nesy**: bringing orbit-averaging from *inference-time*
awareness to *learning-time*. Where the paper symmetrizes a fixed posterior over the
knowledge's output-preserving group `G`, this repo asks whether `G`-invariance can be
**baked into the perception during training**, so the *raw* posterior is calibrated on
confusable orbits without any post-hoc averaging.

See `LEARNING_PLAN.md` for the full plan (Task 1 → gradient semiring → differentiable
circuit) and the conceptual framing.

## The method

Both experiments add a **factorized hierarchical head** that realizes the
discrete-base / continuous-fiber structure:

- a **shape** logit per *label/value* (the orbit) separates the orbits — across-orbit,
  supervised; and
- a **within-orbit** logit per *concept* places it inside its orbit — within-orbit,
  continuous.

The concept posterior factorizes `p(c|x) = pi_{orbit(c)}(x) * q_c(x)` (with `q` summing
to 1 inside each orbit), so the label loss sees only `pi`. The within-orbit part is
handled two ways, both evaluated on the **raw** posterior (no post-hoc averaging):

- `arch` — `q` forced uniform on each orbit (`G`-invariance **by construction**);
- `reg`  — `q` learned, pulled to uniform by a within-orbit KL consistency loss
  (`--orbit_lambda`).

Baselines: `base` (one model), `ours-orbit` (the hott-nesy paper's inference-time
orbit-average = uniform within each orbit), and — for `rs_mixed` — a diversity-trained
`BEARS` ensemble.

## Experiments

`method/rs_mixed.py` — **MNIST mixed-identifiability.** One digit `{0..5}`; knowledge
`beta` merges `{1,2}` and `{3,4,5}`, so `G = Z/2 x S3` and orbits have sizes 1, 2, 3.
Self-contained (MNIST auto-downloads). Also computes stabilizer orders and the groupoid
(homotopy) cardinality `sum 1/|Stab|`.

`method/rs_cards.py` — **Single playing-card (real images).** One card from the 52-card
deck (Kaggle 53-class set, joker dropped); the perception predicts the card, supervised
only on the card's **value**:

- `--value_map prodsum`: `value = rank_value * suit_mult`, suits C,D,H,S → {1,2,3,4}.
  The value map is **many-to-one** (e.g. `3♣=6=2♠`), so cards sharing a value form an
  orbit → **reasoning shortcuts**.
- `--value_map sum`: `value = rank_value + suit_off`, suits → {0,13,26,39}. **Injective**
  → every card identifiable → the matched **control**.

`rank_value`: 2..10, J=11, Q=12, K=13, A=14. Orbits = value-classes; identifiable cards
have orbit size 1. This is `rs_mixed` with real card images: the value map is the merging
knowledge, the value-classes are the orbits.

## Setup ([uv](https://docs.astral.sh/uv/))

```
cd method
uv venv --python 3.12
# match torch to your CUDA driver; cu121 works for driver CUDA >= 12.1 (e.g. 12.2):
uv pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install numpy pillow kaggle
```

A GPU is used automatically if present. (If `torch.cuda.is_available()` is `False`,
your torch CUDA build does not match the driver — pick the right index URL from
https://pytorch.org.)

## Data

- **MNIST** (`rs_mixed`) auto-downloads to `~/.cache/hott-nesy/mnist` (override
  `MNIST_ROOT`).
- **Playing cards** (`rs_cards`) come from the Kaggle 53-class set and need a Kaggle API
  token at `~/.kaggle/kaggle.json` (https://www.kaggle.com/settings → "Create New Token"):

  ```
  kaggle datasets download -d gpiosenka/cards-image-datasetclassification \
      -p ~/.cache/hott-nesy/cards-kaggle --unzip
  ```

  Override the location with `CARDS_ROOT`.

## Run

```
cd method
uv run rs_mixed.py --base_seeds 8 --bears_k 5 --epochs 4 --orbit_lambda 1.0 --out results_mixed.json
uv run rs_cards.py --value_map prodsum --seeds 3 --epochs 25 --out results_cards_prodsum.json
uv run rs_cards.py --value_map sum     --seeds 3 --epochs 25 --out results_cards_sum.json
```

## Full reproducibility

`reproduce.sh` runs everything end-to-end (creates the venv, installs deps, downloads the
card data, runs all three experiments). It expects `uv` and `~/.kaggle/kaggle.json`:

```
./reproduce.sh
```

Outputs `method/results_mixed.json`, `results_cards_prodsum.json`, `results_cards_sum.json`.
