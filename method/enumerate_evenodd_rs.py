"""
Enumerate the reasoning shortcuts of RSBench MNAdd-EvenOdd, and classify them as
PERMUTATIONS (a label-preserving bijection -> orbit-averaging applies) vs COLLAPSES
(non-injective digit merges -> outside the orbit/HoTT framework; need anti-collapse).

A reasoning shortcut is a single shared digit map A: {0..9}->{0..9} with
A(a)+A(b) == a+b for every training pair (a,b) (so the SUM label is preserved).
Training support is the EvenOdd filtrate (datasets/shortcutmnist.py:155+).
"""

import itertools as it

# EvenOdd training pairs (unordered; the sum constraint is symmetric so swaps add nothing)
PAIRS = [(0, 6), (2, 8), (4, 6), (4, 8), (1, 5), (3, 7), (1, 9), (3, 9)]
EVEN = [0, 2, 4, 6, 8]
ODD = [1, 3, 5, 7, 9]


def solve_component(digits, pairs):
    """All maps A on `digits` (values 0..9) preserving a+b on the component's pairs."""
    sols = []
    for vals in it.product(range(10), repeat=len(digits)):
        A = dict(zip(digits, vals))
        if all(A[a] + A[b] == a + b for (a, b) in pairs):
            sols.append(A)
    return sols


def main():
    even_pairs = [(a, b) for (a, b) in PAIRS if a in EVEN and b in EVEN]
    odd_pairs = [(a, b) for (a, b) in PAIRS if a in ODD and b in ODD]
    even_sols = solve_component(EVEN, even_pairs)
    odd_sols = solve_component(ODD, odd_pairs)

    total = len(even_sols) * len(odd_sols)
    bij, coll = 0, 0
    examples_coll = []
    for es in even_sols:
        for os_ in odd_sols:
            A = {**es, **os_}
            img = [A[d] for d in range(10)]
            if len(set(img)) == 10:
                bij += 1
            else:
                coll += 1
                if len(examples_coll) < 4 and A != {d: d for d in range(10)}:
                    examples_coll.append(img)

    print(f"EvenOdd training pairs: {PAIRS}")
    print(f"even-component solutions: {len(even_sols)}   odd-component solutions: {len(odd_sols)}")
    print(f"total label-preserving shared maps (RS): {total}")
    print(f"  PERMUTATIONS (bijections, orbit-averaging applies): {bij}")
    print(f"  COLLAPSES   (non-injective, outside orbit/HoTT):    {coll}")
    print(f"  example collapse maps A(0..9): {examples_coll}")
    ident = {d: d for d in range(10)}
    print(f"  identity present: {ident in [{**e, **o} for e in even_sols for o in odd_sols]}")
    print("\nReading: if PERMUTATIONS == 1 (identity only), orbit-averaging is INERT on this")
    print("task -- its shortcuts are collapses, which need anti-collapse/coverage, not symmetrization.")


if __name__ == "__main__":
    main()
