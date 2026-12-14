# OrbitA data appendix

The [extended paper](https://arxiv.org/abs/2612.16741) describes the tasks in sections A and C of the technical appendix. The generators live alongside the training code. These recipes reproduce the released generators. The seed-zero checksums are fresh reference exports, not evidence of identity with every historical run.

## Sources and permissions

* Original OrbitA code, including generators and Lean proofs, uses the [BSD 3-Clause license](LICENSE). This grant excludes third-party materials, in particular the adapted NeSyDM files `nesydm/simple_nesy_diff.py` and `nesydm/util.py`. See [upstream provenance](nesydm/README.md). Obtain applicable permissions from the original providers.
* To the extent the OrbitA contributors hold rights in the generated graph structures, Sudoku grids, task labels, split assignments and synthetic embeddings, they license those contributions under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the OrbitA contributors, link the [paper](https://arxiv.org/abs/2612.16741) and license, and indicate changes. Research and commercial reuse are allowed.
* MNIST images and labels remain subject to their original terms. Cite LeCun, Cortes and Burges, The MNIST Database of Handwritten Digits. The [torchvision loader](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html) downloads the original images into `~/.cache/orbita/mnist` or `MNIST_ROOT`. We distribute no images. For MNIST tasks we export local indices and task labels. Index the first 50,000 training images for train, the remaining 10,000 for validation (index 0 means original image 50,000), and the official test set for test. Normalize pixels with (pixel / 255 − 0.1307) / 0.3081.
* Kandinsky and MNLogic use [RSBench](https://github.com/unitn-sml/rsbench-code) material under upstream terms. Cite Bortolotti et al., A Neuro-Symbolic Benchmark Suite for Concept Quality and Reasoning Shortcuts, NeurIPS 2024. Set KANDINSKY_ROOT to the directory with train and test folders of paired numbered PNG and joblib files. The default training cap is 5,000. MNLogic accepts --data_dir and uses its supplied splits. Neither benchmark is redistributed or relicensed.

## Generate and verify

Run from the repository root with the dependencies in requirements.txt. Each output directory must be new.

```bash
python method/export_splits.py conn --V 10 --seed 0 --out data/conn10
python method/export_splits.py synthetic --V 20 --noise 0.5 --out data/synthetic
python method/export_splits.py sudoku --out data/sudoku
```

Each directory contains one NPZ per split and a JSON manifest. Compare the splits field with [reference checksums](split_checksums.json) for default arguments at seed 0. SHA-256 covers the C-order bytes of each uncompressed array. For synthetic tasks the arrays contain features, concepts and labels. For other tasks they contain indices and labels. Only synthetic runs use dimension and noise. Only reach and connsub use L and A, respectively.

| Task | Construction | Train / validation / test | Seeds for those splits |
|---|---|---|---|
| conn, col3, bip, ham, reach, connsub | MNIST pairs encode edges. Connectivity uses 6, 8 or 10 vertices with 7, 9 or 12 edges. Hamiltonicity uses 8 vertices, terminal connectivity 10 and the others 6. Reach uses L=3 or 4. Terminal counts are 5, 7, 9 or 10. | 8000 / 4000 / 4000 | s / s+777 / 424242 |
| sudoku | Generate a 4×4 grid by backtracking, perturb negatives and render with MNIST digits 0–3 | 8000 / 4000 / 4000 | s / s+777 / 424242 |
| hasrep | Four MNIST digits, balanced repeat versus distinct sampling | 30000 / 10000 / 10000 | s / 999 / 999 |
| synthetic | Four discrete values from 20, 50 or 100 categories, Gaussian embeddings with seed 1234 and additive noise | 16000 / none / 4000 | s / none / 9999 |

The synthetic export follows the sweep configuration (48 dimensions). Set --synthetic-count 20000 --dim 32 for the standalone trainer defaults. Use matching noise, V and seed for both commands. The synthetic and Kandinsky controls select the highest test accuracy across epochs. Treat those as descriptive controls. Graph and Sudoku trainers use validation selection.
