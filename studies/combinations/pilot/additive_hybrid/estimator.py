"""Direct half-sum of the two UNMODIFIED local NLL surrogates.

Sources: method/groupavg_rloo.py::{indecater_loss,rloo_loss,_score}; saved
primary source ML-KULeuven/catlog network.py::indecater_grads (returned branch).
The original denominator floors, score detachments and SNIS weights are native.
"""
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'method'))
import groupavg_rloo as base


def component(p,y,K,M,reward,kind,seed):
    diagnostics={}
    counts=[]
    denom=p.detach().new_zeros(len(p))
    def observed(w):
        nonlocal denom
        labels=reward(w)
        r=(labels.long()==y.reshape(len(y),*([1]*(labels.ndim-1)))).float()
        counts.append(r.detach().sum())
        if kind=='indecater':
            i=len(counts)-1
            denom=denom+(r.mean(1)*p[:,i,:].detach()).sum(-1)
        else:
            denom=r.mean(1).detach()
        return labels
    devices=[p.device.index if p.device.index is not None else torch.cuda.current_device()] if p.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        # Seeds are disjoint deterministic streams, independent of orbit draws and
        # of model initialization/data order. No sampled worlds are shared.
        torch.manual_seed(seed)
        if p.is_cuda:torch.cuda.manual_seed(seed)
        loss=(base.indecater_loss(p,y,K,observed,'nll') if kind=='indecater'
              else base.rloo_loss(p,y,K,M,observed,'nll'))
    diagnostics.update(reward_count=float(torch.stack(counts).sum()),
        clipped_fraction=float((denom<1e-8).float().mean()),
        denominator_mean=float(denom.mean()),denominator_min=float(denom.min()))
    return loss,diagnostics


def losses(p,y,K,M,reward,update_seed):
    li,di=component(p,y,K,M,reward,'indecater',update_seed)
    lo,do=component(p,y,K,M,reward,'orbit',update_seed+1000000000)
    # Appendix D, equal-loss average. Each estimator contributes half its gradient.
    return 0.5*li+0.5*lo,li,lo,di,do
