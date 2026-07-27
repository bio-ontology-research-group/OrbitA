"""Stage 3 -- program-evaluation TIMING for Hamiltonicity, the cost axis that tab:cost (batched wall-clock)
hides. Two regimes:
  BATCHED-GPU: time the batched Held-Karp reward over a whole step's worth of worlds. At our sizes it is
    launch-/memory-bound, so scoring OrbitA-K16's 16*B worlds vs RLOO-K256's 256*B worlds costs about the
    same (or RLOO OOMs), and the 16x call saving is invisible -- this is why batched wall-clock misleads.
  UNBATCHED per-world: time solving ONE graph at a time (a real NP-hard oracle is not a batched GPU kernel).
    Program time per step = (solver calls) * (per-world time). OrbitA-K16 makes 16*B calls, RLOO-K256 makes
    256*B, IndeCateR-K256 makes 256*n*V*B: the call-count ratios (tab:ham) become wall-clock ratios, and the
    absolute gap grows with V because Held-Karp is O(2^V V^2).
Sweep V in {8,10,12,14}. Batch B=128 instances/step. Save per-V results incrementally (json + log) so a
partial run is usable. Meant to run unattended on the workstation.
"""
import time, json, os, argparse
import numpy as np
import torch
import graph_train as gt

B = 128                                   # instances per gradient step
CONFIGS = [("orbita", 16, 64), ("rloo", 64, 0), ("rloo", 256, 0), ("indecater", 256, 0)]


def gen_worlds(V, m, N, seed):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.integers(0, V, size=(N, 2 * m)), dtype=torch.long)


def ham_one(row, V, m):
    """Single-graph Held-Karp (numpy bitmask): one unbatched solver call."""
    e = row.reshape(m, 2)
    adj = np.zeros((V, V), bool)
    for u, v in e:
        adj[u, v] = adj[v, u] = True
    FULL = (1 << V) - 1
    dp = np.zeros((1 << V, V), bool); dp[1, 0] = True
    for S in range(1, 1 << V):
        if not S & 1:
            continue
        for j in range(1, V):
            if not (S >> j) & 1:
                continue
            dp[S, j] = (dp[S ^ (1 << j)] & adj[:, j]).any()
    return bool((dp[FULL, 1:] & adj[1:, 0]).any())


def calls_per_step(method, K, n, V):
    return 256 * n * V * B if method == "indecater" else K * B  # per step, over B instances


def time_unbatched(V, m, R, seed):
    w = gen_worlds(V, m, R, seed).numpy()
    t0 = time.perf_counter()
    for i in range(R):
        ham_one(w[i], V, m)
    return (time.perf_counter() - t0) / R          # seconds per world


def time_batched(V, m, N, seed, dev):
    gt.V, gt.M_EDGES = V, m
    w = gen_worlds(V, m, N, seed).to(dev)
    try:
        gt.has_hamiltonian_cycle(w)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    except RuntimeError:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return None                                 # OOM
    reps = 5
    t0 = time.perf_counter()
    for _ in range(reps):
        gt.has_hamiltonian_cycle(w)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Vs", nargs="*", type=int, default=[8, 10, 12, 14])
    ap.add_argument("--out", default="runs_ham_timing")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logf = open(os.path.join(args.out, "timing.log"), "w")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    log(f"Stage 3 Hamiltonicity timing | B={B} dev={dev} Vs={args.Vs}")
    results = {}
    for V in args.Vs:
        m = V + 1                                   # edges (n = 2*(V+1))
        n = 2 * m
        # per-world time: fewer reps at large V (each solve is O(2^V V^2))
        R = max(20, min(400, int(2_000_000 / (2 ** V))))
        tw = time_unbatched(V, m, R, args.seed)
        log(f"V={V:2d} m={m} | per-world unbatched = {tw*1e3:.3f} ms  (R={R})")
        # batched GPU reward over a step's worth of worlds, per config
        batched = {}
        for method, K, M in CONFIGS:
            N = calls_per_step(method, K, n, V)
            tb = time_batched(V, m, N, args.seed, dev)
            batched[f"{method}_K{K}"] = None if tb is None else round(tb * 1e3, 3)
            tag = "OOM" if tb is None else f"{tb*1e3:.2f} ms"
            log(f"       batched {method:9s} K{K:<3d} N={N:>7d} worlds/step -> {tag}")
        # unbatched projected program time per step = calls * per-world time
        unbatched = {}
        for method, K, M in CONFIGS:
            c = calls_per_step(method, K, n, V)
            unbatched[f"{method}_K{K}"] = dict(calls=c, sec=round(c * tw, 4))
            log(f"       unbatched {method:9s} K{K:<3d} calls={c:>9d} -> {c*tw:.3f} s/step")
        # headline ratio
        o = unbatched["orbita_K16"]["sec"]; r = unbatched["rloo_K256"]["sec"]
        log(f"       >>> unbatched OrbitA-K16 {o:.3f}s vs RLOO-K256 {r:.3f}s  = {r/o:.1f}x")
        results[f"V{V}"] = dict(per_world_ms=round(tw * 1e3, 4), R=R, batched_ms=batched,
                                unbatched=unbatched, ratio_rlooK256_over_orbitK16=round(r / o, 2))
        json.dump(results, open(os.path.join(args.out, "timing.json"), "w"), indent=1)  # incremental
    log(f"WROTE {args.out}/timing.json")
    logf.close()


if __name__ == "__main__":
    main()
