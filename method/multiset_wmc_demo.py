"""
Controlled demonstration that flat WMC is MIS-SPECIFIED (not just miscalibrated) when the
latent worlds are unordered multisets generated up-to-iso, and that the groupoid /
homotopy-cardinality correction (weight by |Aut|) fixes it. No training: pure inference,
so the bias is analytic and the sign is unambiguous.

Generative truth (up-to-iso):
  1. sample a multiset M of size n over an alphabet of size V, UNIFORMLY over multisets;
  2. place its elements in n exchangeable slots in random order -> tuple t;
  3. each slot emits a noisy soft observation p_i (a perceptor of accuracy ~alpha).

Inference: score every candidate multiset M' by
  flat(M')     = sum over DISTINCT tuples of M' of prod_i p_i(tuple_i)     # standard WMC
  groupoid(M') = flat(M') * |Aut(M')|                                       # up-to-iso count
MAP = argmax. |Aut(M)| = prod_v (count_v!).

Claim: flat's implied multiset prior ∝ n!/|Aut| over-weights all-distinct, so flat
mis-reads repeated-digit examples as all-distinct; groupoid is unbiased.

Run: python3 multiset_wmc_demo.py
"""

import itertools as it
import math
import random


def aut(M):
    counts = {}
    for v in M:
        counts[v] = counts.get(v, 0) + 1
    p = 1
    for c in counts.values():
        p *= math.factorial(c)
    return p


def has_repeat(M):
    return len(set(M)) < len(M)


def softmax(xs):
    m = max(xs)
    es = [math.exp(x - m) for x in xs]
    s = sum(es)
    return [e / s for e in es]


def noisy_obs(true_tuple, V, alpha, rng):
    """Per-slot soft distribution peaked at the true value (perceptor of strength alpha)."""
    obs = []
    for v_true in true_tuple:
        logits = [alpha if v == v_true else 0.0 for v in range(V)]
        logits = [l + rng.gauss(0, 1.0) for l in logits]      # perceptual noise
        obs.append(softmax(logits))
    return obs


def score(Mp, obs):
    """Standard WMC of multiset Mp: sum over DISTINCT tuples of prod_i p_i(tuple_i)."""
    s = 0.0
    for u in set(it.permutations(Mp)):
        prod = 1.0
        for i, v in enumerate(u):
            prod *= obs[i][v]
        s += prod
    return s


def run(V=6, n=3, alpha=2.5, trials=6000, seed=0):
    rng = random.Random(seed)
    multisets = [tuple(m) for m in it.combinations_with_replacement(range(V), n)]
    auts = {M: aut(M) for M in multisets}

    stats = {"flat": {"all": [0, 0], "rep": [0, 0], "dist": [0, 0], "pred_dist": 0},
             "card": {"all": [0, 0], "rep": [0, 0], "dist": [0, 0], "pred_dist": 0}}

    for _ in range(trials):
        M_true = multisets[rng.randrange(len(multisets))]      # UNIFORM over multisets
        t = list(M_true); rng.shuffle(t)
        obs = noisy_obs(t, V, alpha, rng)

        flat = {M: score(M, obs) for M in multisets}
        card = {M: flat[M] * auts[M] for M in multisets}
        map_flat = max(multisets, key=lambda M: flat[M])
        map_card = max(multisets, key=lambda M: card[M])

        bucket = "rep" if has_repeat(M_true) else "dist"
        for name, pred in (("flat", map_flat), ("card", map_card)):
            ok = 1 if sorted(pred) == sorted(M_true) else 0
            stats[name]["all"][0] += ok; stats[name]["all"][1] += 1
            stats[name][bucket][0] += ok; stats[name][bucket][1] += 1
            if not has_repeat(pred):
                stats[name]["pred_dist"] += 1

    def acc(a):
        return a[0] / a[1] if a[1] else float("nan")

    print(f"multiset recovery  V={V} n={n} alpha={alpha} trials={trials}  (data ~ uniform over multisets)")
    print(f"  true all-distinct frac: {stats['flat']['dist'][1]/trials:.3f}   "
          f"true has-repeat frac: {stats['flat']['rep'][1]/trials:.3f}")
    print("  method   overall   on all-distinct   on has-repeat   frac-predicted-all-distinct")
    for name in ("flat", "card"):
        s = stats[name]
        print(f"  {name:<6}   {acc(s['all']):.3f}     {acc(s['dist']):.3f}           "
              f"{acc(s['rep']):.3f}          {s['pred_dist']/trials:.3f}")
    print("\nReading: flat WMC is biased toward all-distinct (its implied multiset prior is")
    print("proportional to n!/|Aut|), so it under-recovers HAS-REPEAT examples and over-predicts")
    print("all-distinct. groupoid (x|Aut|) matches the uniform-over-multiset truth -> unbiased.")


if __name__ == "__main__":
    run()
