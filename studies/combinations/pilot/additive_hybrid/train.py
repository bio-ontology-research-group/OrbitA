"""Approved A7-terminal and L3-reachability paper cases; original stopping protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT/'method'))
import groupavg_rloo as base
import graph_train as graph
from estimator import losses as additive_losses


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['connsub','reach'], required=True)
    ap.add_argument('--method', choices=['additive'], required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=1000)
    ap.add_argument('--patience', type=int, default=120)
    ap.add_argument('--seconds', type=int, default=0)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required: no silent CPU training fallback')
    torch.set_num_threads(4)
    graph.V, graph.M_EDGES = (10, 12) if args.task=='connsub' else (6, 7)
    base.ORBIT_STAB_A = 7 if args.task=='connsub' else None
    K = 64 if args.task=='connsub' else 8
    M = 64
    lr = 3e-4 if args.task=='reach' or args.method=='orbit' else 1e-4
    out = args.output/args.task/args.method/f'seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    if (out/'epochs.jsonl').exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    cfg = dict(vars(args), output=str(args.output), V=graph.V, m_edges=graph.M_EDGES, L=3 if args.task=='reach' else None, A=base.ORBIT_STAB_A,
        K=K,M=M,lr=lr,bs=128,n_sets=8000,n_val=4000,n_test=4000,
        beta=0,optimizer='Adam',loss='0.5*existing IndeCateR NLL surrogate + 0.5*existing standalone OrbitA NLL surrogate',coefficients=[0.5,0.5],independent_stream_offset=1000000000,diagnostic_backward_passes=2,
        device=torch.cuda.get_device_name(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        versions=dict(torch=torch.__version__,numpy=np.__version__),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in
            [ROOT/'method/graph_train.py',ROOT/'method/groupavg_rloo.py',HERE/'estimator.py',PILOT/'train_more.py',Path(__file__)]})
    (out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    reward = graph.connsub_factory(7) if args.task=='connsub' else graph.reachable_within_factory(3)
    gen = graph.gen_connsub_factory(7) if args.task=='connsub' else graph.gen_reach_factory(3)
    xtr,ytr = base.load(True)
    xte,yte = base.load(False)
    xval,yval = xtr[50000:],ytr[50000:]
    xtr,ytr = xtr[:50000],ytr[:50000]
    tr,tl = gen(ytr,8000,args.seed)
    va,vl = gen(yval,4000,args.seed+777)
    te,tel = gen(yte,4000,424242)
    np.savez_compressed(out/'dataset_indices.npz',train_idx=tr.numpy(),train_y=tl.numpy(),
        val_idx=va.numpy(),val_y=vl.numpy(),test_idx=te.numpy(),test_y=tel.numpy())
    parity={}
    for control in ('indecater','orbit'):
        control_dir=PILOT/'runs_more'/args.task/control/f'seed{args.seed}'
        saved=json.loads((control_dir/'config.json').read_text())
        for source in ('method/graph_train.py','method/groupavg_rloo.py'):
            assert saved['source_sha256'][source]==sha(ROOT/source), 'Source mismatch: '+source
        with np.load(control_dir/'dataset_indices.npz') as old, np.load(out/'dataset_indices.npz') as new:
            assert old.files==new.files
            for key in old.files:assert np.array_equal(old[key],new[key]), 'Dataset mismatch: '+key
        parity[control]=dict(source_parity=True,dataset_parity=True,lr=saved['lr'])
    (out/'control_parity.json').write_text(json.dumps(parity,indent=2)+'\n')
    base.set_seed(args.seed)
    model = base.CNN(V=graph.V).cuda()
    opt = torch.optim.Adam(model.parameters(),lr=lr)
    best,since = -1.,0
    start = time.monotonic()
    total_calls=0
    completed=0
    stop='epoch_cap'
    for ep in range(args.epochs):
        # Independent shuffling makes each method see the same examples/order.
        rng = torch.Generator().manual_seed(100000+args.seed*10000+ep)
        order=torch.randperm(len(tr),generator=rng)
        model.train()
        torch.cuda.synchronize()
        t0=time.monotonic()
        loss_values=[]; norm=[]; diagnostics=[]
        for step,j in enumerate(range(0,len(tr),128)):
            # Same sampled-world RNG seed, regardless of the previous method's
            # consumption of random numbers. Orbit pool consumes its own tail.
            torch.manual_seed(10000000+args.seed*100000+ep*100+step)
            ids=order[j:j+128]
            p=base.probs(model,xtr[tr[ids]].cuda())
            y=tl[ids].cuda()
            # Appendix D. Derive a separate sampling seed for each training run, epoch and minibatch.
            loss,li,lo,di,do=additive_losses(p,y,K,M,reward,10000000+args.seed*100000+ep*100+step)
            params=tuple(model.parameters())
            gi=torch.autograd.grad(li,params,retain_graph=True)
            go=torch.autograd.grad(lo,params,retain_graph=True)
            ni=sum(g.detach().square().sum() for g in gi).sqrt()
            no=sum(g.detach().square().sum() for g in go).sqrt()
            dot=sum((a.detach()*b.detach()).sum() for a,b in zip(gi,go))
            diagnostics.append(dict(indecater_loss=float(li.detach()),orbit_loss=float(lo.detach()),
                indecater_gradient_norm=float(ni),orbit_gradient_norm=float(no),gradient_dot=float(dot),
                gradient_cosine=float(dot/(ni*no)) if ni>0 and no>0 else None,
                gradient_cosine_defined=bool(ni>0 and no>0),
                indecater_over_orbit_norm=float(ni/no) if no>0 else None,
                **{'indecater_'+k:v for k,v in di.items()},**{'orbit_'+k:v for k,v in do.items()}))
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss epoch {ep}, step {step}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn=torch.sqrt(sum(v.grad.detach().square().sum() for v in model.parameters() if v.grad is not None))
            if not torch.isfinite(gn):
                raise FloatingPointError(f'Nonfinite gradient epoch {ep}, step {step}')
            opt.step()
            loss_values.append(float(loss.detach()));norm.append(float(gn))
            diagnostics[-1]['sum_gradient_norm']=float(gn)
            diagnostics[-1].update(epoch=ep,step=step,batch_size=len(ids))
            with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(diagnostics[-1])+'\n')
            total_calls+=len(ids)*K*(2*graph.M_EDGES*graph.V+1)
        torch.cuda.synchronize()
        train_secs=time.monotonic()-t0
        vp,vpred=graph.predict(model,xval,va,reward)
        # Metrics are recomputed from saved predictions, including validation.
        np.savez_compressed(out/'val_latest.npz',pred_label=vpred.numpy(),true_label=vl.numpy(),epoch=ep)
        with np.load(out/'val_latest.npz') as d:
            val=float((d['pred_label']==d['true_label']).mean())
        improved=val>best+1e-4
        if improved:
            best,since=val,0
            tp,tpr=graph.predict(model,xte,te,reward)
            np.savez_compressed(out/'best_predictions.npz',concept_probs=tp.numpy(),pred_label=tpr.numpy(),
                true_label=tel.numpy(),true_concepts=yte[te].numpy(),epoch=ep)
            np.savez_compressed(out/'best_validation.npz',concept_probs=vp.numpy(),pred_label=vpred.numpy(),
                true_label=vl.numpy(),true_concepts=yval[va].numpy(),epoch=ep)
            torch.save(model.state_dict(),out/'best.pt')
        else:
            since+=1
        record=dict(epoch=ep,train_loss=float(np.mean(loss_values)),val_acc=val,best_val=best,
            train_seconds=train_secs,elapsed_seconds=time.monotonic()-start,
            cumulative_program_entries=total_calls,gradient_norm=float(np.mean(norm)),
            **{key:float(np.mean([d[key] for d in diagnostics if d[key] is not None])) if any(d[key] is not None for d in diagnostics) else None for key in diagnostics[0] if key not in ('epoch','step','batch_size')})
        with (out/'epochs.jsonl').open('a') as f:
            f.write(json.dumps(record)+'\n')
        completed=ep+1
        print(json.dumps(record),flush=True)
        if since>=args.patience:
            stop='patience';break
        if args.seconds and time.monotonic()-start>=args.seconds:
            stop='wall_time_cap';break
    with np.load(out/'best_predictions.npz') as d:
        acc=float((d['pred_label']==d['true_label']).mean())
        best_ep=int(d['epoch'])
    summary=dict(status='complete',stop_reason=stop,epochs=completed,best_epoch=best_ep,test_accuracy=acc,
        escaped=acc>0.7,best_val=best,elapsed_seconds=time.monotonic()-start,
        program_entries=total_calls,config=cfg)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    main()
