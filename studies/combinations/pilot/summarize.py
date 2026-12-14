"""Compute appendix combination accuracy from the three paired predictions."""
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
for task in ("connsub", "reach"):
    for method in ("indecater", "orbit", "hybrid", "additive"):
        runs = root / ("additive_hybrid/runs" if method == "additive" else "runs_more")
        scores = []
        for seed in range(3):
            with np.load(runs / task / method / f"seed{seed}" / "best_predictions.npz") as data:
                scores.append(np.mean(data["pred_label"] == data["true_label"]))
        print(task, method, "mean", np.mean(scores), "population SD", np.std(scores))
