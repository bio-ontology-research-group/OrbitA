# Task specifications (input / concepts / label / worlds / symmetry)

Reference for the paper appendix and for us. Vocabulary:
- **Input** `x`: what the perception model sees.
- **Concepts** `w`: the latent categorical variables the perception predicts (a *concept assignment*).
- **Label** `y`: the supervised target; `y = phi(w)` for a fixed program `phi`.
- **Worlds**: the concept assignments that satisfy the query, `{w : phi(w) = y}` (the *models*, in logic
  terms). A **reasoning shortcut** exists when many worlds map to the same label (label underdetermines
  concepts).
- **Reward symmetry group** `G`: transformations of `w` with `phi(g.w) = phi(w)` for all `w` (so the
  reward `r(w)=1[phi(w)=y]` is `G`-invariant). Orbit-averaging averages the score over `G`; it requires
  `G` non-trivial and is only valid over a group that genuinely fixes the reward.

## Our controlled tasks (S_V value-relabeling symmetry)

### has-a-repeat
- **Input**: `n` (=4) MNIST images, each a digit restricted to a value support `{0,...,V-1}` (`V<=10`).
- **Concepts**: `w = (w_1,...,w_n)`, each `w_i in {0,...,V-1}` (the digit values).
- **Label**: `y = 1` iff two of the `n` digits are equal (equivalently, fewer than `n` distinct values).
- **Worlds**: `y=1` -> all assignments with at least one repeated value; `y=0` -> all-distinct assignments.
- **Symmetry**: `S_V` (relabel the digit values); the label depends only on the equality pattern, so
  `|G| = V!`. This is the canonical reasoning-shortcut task we use.

### ge3distinct
- **Input / concepts**: as has-a-repeat.
- **Label**: `y = 1` iff the `n` digits show at least 3 distinct values (equivalently, at most one
  coinciding pair). A threshold-2 predicate on the coincidence count (harder than has-a-repeat's
  threshold-1 "any coincidence").
- **Worlds**: assignments with `>=3` (or `<3`) distinct values.
- **Symmetry**: `S_V`.

### synthetic scale task (scale_synth.py)
- **Input**: `n` synthetic items; item for value `v` is a fixed random prototype embedding plus Gaussian
  noise of std `noise` (the perception-difficulty knob). `V` is a free parameter (not capped at 10).
- **Concepts / label / symmetry**: has-a-repeat over the `n` values (`S_V`). Used to sweep `V`, `noise`,
  and sample budget `K` where real datasets cannot.

## Negatives (reward symmetry absent or not S_V)

### parity (RSBench MNISTLogic / xor)
- **Input**: `n` MNIST images each rendered as a bit `0/1`. **Concepts**: `n` bits. **Label**: XOR of the
  bits. **Symmetry**: even-number-of-bit-flips (a small group), NOT `S_V`. Orbit over `S_V` is invalid;
  the even-flip group is small, so little to gain. Predicted (and observed) negative.

### sum-threshold (sumge)
- **Label**: `y = 1` iff the sum of the `n` values `>=` a threshold. The sum is NOT invariant under value
  relabeling, so there is no large `S_V` symmetry to exploit (only position permutation, handled by
  weight sharing). Predicted (and observed) negative.

### MNIST-Addition (RSBench mnist)
- **Label**: sum of two digits. **Symmetry**: sum-preserving relabelings (a messy group on a bounded
  digit range), NOT `S_V`. Orbit over `S_V` would bias the gradient -> excluded for our S_V implementation.

## RSBench benchmarks that DO fit (equality over categorical attributes -> S_V)

### Kandinsky (RSBench kandinsky) -- grounded from generated data 2026-07-07
- **Input**: one RGBA image `360x120` = **3 figures side by side**, each figure a `120x120` panel drawn
  with **3 colored shapes**.
- **Concepts**: per figure, 3 objects x (shape, color); shape in {square,circle,triangle}, color in
  {red,yellow,blue} (V=3 each; encoded color 1-3, shape 4-6). So 3 figures x 3 objects x 2 attributes =
  18 categorical concepts per instance. joblib: `{"label": bool, "meta": {"concepts": [[...6 per figure...],
  x3]}}`.
- **Label**: binary -- whether the 3 figures satisfy the pattern rule (config `logic` + `aggregator_logic`).
  [TODO: transcribe the exact rule from kandinksy.yml when building the loader.]
- **Worlds**: concept assignments consistent with the label under the rule.
- **Symmetry**: `S_3` over colors and/or shapes IF the rule is relabeling-invariant (equality/pattern
  predicates are). Established benchmark => external validity; `countrss` gives a formal `|G|`.
- **Perception note**: needs a SCENE -> per-object-slot model (18 concepts from one image), unlike our
  per-item MNIST setup (n independent CNN passes). This is the main integration cost.

### CLEVR (RSBench clevr)
- **Input**: a CLEVR image with 2 objects (3D rendered -> hard perception).
- **Concepts**: per object: color, shape, material, size (categorical, per-attribute vocabularies).
- **Label**: `And(Eq(color_1,color_2), Eq(shape_1,shape_2), Eq(material_1,material_2))` = "the two objects
  share color, shape, and material."
- **Worlds**: assignments where the two objects' attributes agree (or not), per the label.
- **Symmetry**: `S_V` over each attribute (equality is relabeling-invariant). Hard perception + correct
  symmetry -> the strongest real-benchmark test for the small-K reliability claim.
