"""Export OrbitA task splits using the trainers' own generators."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

import graph_train as graph
import groupavg_rloo as repeat
import scale_synth
import sudoku_train


def digest(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["conn", "reach", "col3", "bip", "connsub",
                                         "ham", "sudoku", "hasrep", "synthetic"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--V", type=int)
    parser.add_argument("--L", type=int, choices=[3, 4], default=3)
    parser.add_argument("--A", type=int, choices=[5, 7, 9, 10], default=5)
    parser.add_argument("--synthetic-count", type=int, default=16000)
    parser.add_argument("--noise", type=float, default=0.5)
    parser.add_argument("--dim", type=int, default=48)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    task = args.task
    defaults = {"ham": 8, "connsub": 10, "hasrep": 10, "sudoku": 4, "synthetic": 20}
    v = defaults.get(task, 6)
    allowed = {"conn": [6, 8, 10], "synthetic": [20, 50, 100]}.get(task, [v])
    if args.V is not None and args.V not in allowed:
        parser.error(f"{task} requires V in {allowed}")
    args.V = args.V or v
    if args.synthetic_count < 1 or args.seed < 0 or args.dim < 1 or args.noise < 0:
        parser.error("Use a nonnegative seed and noise, and positive dimension")
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(parameters={k: val for k, val in vars(args).items() if k != "out"},
                torch=str(torch.__version__), python=platform.python_version(),
                numpy=np.__version__, splits={}, license="See DATASETS.md")
    if task == "synthetic":
        embedding = torch.randn(args.V, args.dim, generator=torch.Generator().manual_seed(1234))
        plan = [("train", args.synthetic_count, args.seed), ("test", 4000, 9999)]
    else:
        train = repeat.load(True)[1]
        pools = {"train": train[:50000], "validation": train[50000:], "test": repeat.load(False)[1]}
        graph.V, graph.M_EDGES = args.V, {6: 7, 8: 9, 10: 12}.get(args.V, 0)
        generate = dict(conn=graph.gen_conn_sets, ham=graph.gen_ham_sets,
                        col3=graph.gen_color_sets, bip=graph.gen_2col_sets,
                        reach=graph.gen_reach_factory(args.L), connsub=graph.gen_connsub_factory(args.A),
                        sudoku=sudoku_train.gen_sudoku_sets).get(task)
        plan = [("train", 8000, args.seed), ("validation", 4000, args.seed + 777), ("test", 4000, 424242)]
        if task == "hasrep":
            plan = [("train", 30000, args.seed), ("validation", 10000, 999), ("test", 10000, 999)]
    for split, count, seed in plan:
        if task == "synthetic":
            features, labels, concepts = scale_synth.make_data(
                args.V, 4, count, seed, args.dim, args.noise, embedding)
            arrays = dict(features=features, concepts=concepts, labels=labels)
        else:
            pool = pools[split]
            if task == "hasrep":
                indices, labels = repeat.make_sets_balanced(pool, 4, count, seed, args.V)
            else:
                indices, labels = generate(pool, count, seed)
            arrays = dict(indices=indices, labels=labels)
        arrays = {key: tensor.cpu().numpy() for key, tensor in arrays.items()}
        np.savez_compressed(args.out / f"{split}.npz", **arrays)
        meta["splits"][split] = dict(seed=seed, count=count, sha256={
            key: digest(value) for key, value in arrays.items()})
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
