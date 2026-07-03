"""
DeepProbLog on has-a-repeat (n=3): the exact-WMC (SDD) baseline, to check whether it TIES
our lifted-exact circuit (both are neural perceptor + exact WMC). Run from this directory.

Run: uv run python dpl_hasrepeat.py --train 3000 --test 1000 --epochs 3
"""
import argparse
from typing import Mapping, Iterator

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from problog.logic import Term, Constant

from deepproblog.dataset import Dataset
from deepproblog.engines import ExactEngine
from deepproblog.model import Model
from deepproblog.network import Network
from deepproblog.query import Query
from deepproblog.train import train_model
from deepproblog.dataset import DataLoader

N = 3
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
MNIST = {s: torchvision.datasets.MNIST("data/", train=(s == "train"), download=True, transform=transform)
         for s in ("train", "test")}


class MNISTImages(Mapping[Term, torch.Tensor]):
    def __init__(self, subset): self.subset = subset; self.dataset = MNIST[subset]
    def __iter__(self) -> Iterator: return iter(())
    def __len__(self): return len(self.dataset)
    def __getitem__(self, item): return self.dataset[int(item[0])][0]


class MNIST_Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, 6, 5), nn.MaxPool2d(2, 2), nn.ReLU(True),
                                     nn.Conv2d(6, 16, 5), nn.MaxPool2d(2, 2), nn.ReLU(True))
        self.classifier = nn.Sequential(nn.Linear(16 * 4 * 4, 120), nn.ReLU(),
                                        nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10), nn.Softmax(1))

    def forward(self, x):
        return self.classifier(self.encoder(x).view(-1, 16 * 4 * 4))


class HasRepeatDataset(Dataset):
    def __init__(self, subset, n_ex): self.subset = subset; self.dataset = MNIST[subset]; self.n_ex = n_ex
    def __len__(self): return self.n_ex

    def _idxs(self, i): return [(N * i + k) % len(self.dataset) for k in range(N)]

    def label(self, i):
        digs = [int(self.dataset[j][1]) for j in self._idxs(i)]
        return 1 if len(set(digs)) < N else 0

    def to_query(self, i) -> Query:
        imgs = [Term("tensor", Term(self.subset, Constant(j))) for j in self._idxs(i)]
        return Query(Term("has_repeat", *imgs), p=float(self.label(i)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000); ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()

    net = MNIST_Net(); network = Network(net, "mnist_net", batching=True)
    network.optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    model = Model("hasrepeat.pl", [network]); model.set_engine(ExactEngine(model))
    model.add_tensor_source("train", MNISTImages("train"))
    model.add_tensor_source("test", MNISTImages("test"))

    loader = DataLoader(HasRepeatDataset("train", args.train), 16, False)
    train_model(model, loader, args.epochs, log_iter=200, profile=0)

    # eval: exact P(has_repeat), predict >0.5; report label-acc AND ECE (15-bin)
    import numpy as np
    test = HasRepeatDataset("test", args.test)
    confs, corrs = [], []; pos = 0
    for i in range(len(test)):
        q = test.to_query(i)
        res = model.solve([Query(q.query)])[0]
        p = float(list(res.result.values())[0]) if res.result else 0.0
        lab = int(test.label(i)); pos += lab
        pred = 1 if p > 0.5 else 0
        confs.append(max(p, 1.0 - p)); corrs.append(int(pred == lab))
    confs = np.array(confs); corrs = np.array(corrs); acc = float(corrs.mean())
    edges = np.linspace(0, 1, 16); ece = 0.0
    for b in range(15):
        m = (confs > edges[b]) & (confs <= edges[b + 1])
        if m.any():
            ece += m.mean() * abs(confs[m].mean() - corrs[m].mean())
    print(f"\nDeepProbLog n={N} has-repeat: label-acc {acc:.3f}  label-ECE {ece:.3f}  "
          f"(pos-rate {pos/len(test):.3f}, majority {max(pos, len(test)-pos)/len(test):.3f})")
    print("Compare (3000/8 budget): ours label-acc 0.817, ECE 0.021 ; NeSyDM 0.721=majority")


if __name__ == "__main__":
    main()
