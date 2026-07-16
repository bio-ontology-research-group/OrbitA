# Why RSBench (MNLogic / MNMath) does not exhibit OrbitA's regime

Rigorous check of the Discussion claim that RSBench does not have the large value-relabeling reward
symmetry OrbitA targets. Symmetry groups were **brute-forced from the RSBench source** (`~/Git/rsbench-code`),
not taken from memory. This is the artifact behind the reworded Discussion sentence.

**Regime recap.** For latent concepts c (digit values) and label y = phi(c), the reward-symmetry group is
G = { permutations sigma of the concept VALUE set : phi(sigma . c) = phi(c) for all c }. OrbitA helps when
|G| is large (reward diffuse over a large orbit); it does nothing when G is trivial or tiny.

## What the deployed tasks actually are (source-grounded)

- **MNLogic** = 4 binary MNIST digits, values in {0,1}; deployed label = 4-bit XOR
  `(d1+d2+d3+d4) % 2 == 0`.
  Source: `rsseval/rss/datasets/xor.py` (class `MNLOGIC`), `rsseval/rss/models/xordpl.py:75`,
  `rsseval/rss/models/utils/utils_problog.py:967-969`, generator `rssgen/.../xor_generator.py:60`.
- **MNMath** = 8 MNIST digits, values 0-9; multilabel with two binary outputs:
  sum-equality `(d1+d2)==(d3+d4)` and product-equality `(d5*d6)==(d7*d8)`.
  Source: `rsseval/rss/datasets/mnmath.py`, `rsseval/rss/models/mnmathdpl.py:75-176`,
  `.../utils_problog.py:985` (sum), `:1003` (prod).

## Symmetry groups (brute-forced)

| Task / formula                         | alphabet | reward-symmetry group G      | \|G\| | OrbitA applies? |
|----------------------------------------|----------|------------------------------|-------|-----------------|
| MNLogic 4-bit XOR (deployed)           | {0,1}    | {id, 0<->1}                  | 2     | no (orbit too small) |
| MNLogic generic boolean (e.g. `Or(And(a,b),Not(c))`) | {0,1} | {id} | 1  | no (trivial) |
| MNMath sum-eq `d1+d2=d3+d4`            | {0..9}   | {id, v -> 9-v (reversal)}    | 2     | no |
| MNMath prod-eq `d5*d6=d7*d8`          | {0..9}   | {id, 5<->7}                  | 2     | no |
| MNMath joint label (shared alphabet)   | {0..9}   | G_sum ∩ G_prod = {id}        | 1     | no |
| *(contrast) ten-valued parity-of-sum*  | {0..9}   | S_5 x S_5 (evens/odds interchangeable) | 14400 | **yes** |

Reasoning (verified by brute force):
- Binary XOR is capped at S_2: flipping 0<->1 on all 4 digits is an even number of flips, so XOR is
  preserved (n=4 even); odd arity would break it.
- Sum-equality is preserved only by affine value maps that permute {0..9}; the sole non-identity one is
  the reversal v -> 9-v (since (9-a)+(9-b) = 18-(a+b)).
- Product-equality is preserved only by {id, 5<->7} (0 is forced fixed; 5,7 are primes whose products
  never collide so they interchange; 6 cannot, having many factorizations).
- The joint MNMath label needs one relabeling to preserve both equations; reversal is not in G_prod and
  5<->7 is not in G_sum, so the joint group collapses to the identity.

## Verdict

The old wording "trivial or, for parity, already aligned" was an **overclaim**: the deployed tasks have
**order-2** symmetry (not the identity), and RSBench "parity" is **binary XOR** (order 2), not the
ten-valued parity-of-sum (S_5 x S_5) that OrbitA's regime needs. The correct reason RSBench does not
exhibit the condition: its alphabets/formulas admit only |G| <= 2 symmetries, so the reward is not diffuse
over a large orbit and orbit-averaging has almost nothing to remove. The large-orbit regime requires a
**multi-valued** alphabet where many values share a label class, which RSBench does not contain.
See also [[../TODO.md]] (parity post-submission analysis).
