"""Approved frozen-model edge-count shift; reuse verified clean per-image predictions."""
import pathlib,sys,json,hashlib
import numpy as np
import torch
from torchvision.datasets import MNIST
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parents[1]/'method'))
import graph_train as gt
from groupavg_rloo import MNIST_ROOT
torch.set_num_threads(4)
OUT=ROOT/'structure';PRED=OUT/'predictions';PRED.mkdir(exist_ok=True)
y=MNIST(MNIST_ROOT,train=False,download=False).targets
manifest=json.loads((ROOT/'manifest.json').read_text())

def connected_numpy(world,V):
 # Independent union-find-style reachability audit of symbolic predictions.
 result=[]
 for w in world:
  adj=[set() for _ in range(V)]
  for a,b in w.reshape(-1,2):adj[a].add(b);adj[b].add(a)
  seen={0};stack=[0]
  while stack:
   a=stack.pop()
   for b in adj[a]-seen:seen.add(b);stack.append(b)
  result.append(len(seen)==V)
 return np.array(result,dtype=np.int64)

rows=[];density=[]
for V,counts in [(6,[5,6,7,9,10]),(10,[9,10,12,16,20])]:
 gt.V=V;datasets={}
 for edges in counts:
  gt.M_EDGES=edges
  idx,lab=gt.gen_conn_sets(y,5000,20261028)
  selected=torch.cat([(lab==v).nonzero().flatten()[:2000] for v in [0,1]])
  assert len(selected)==4000
  selected=selected[torch.randperm(4000,generator=torch.Generator().manual_seed(20261029))]
  idx,lab=idx[selected],lab[selected];truth=y[idx].numpy()
  assert np.array_equal(connected_numpy(truth,V),lab.numpy())
  assert np.array_equal(gt.connected(torch.tensor(truth)).long().numpy(),lab.numpy())
  distinct=np.array([len({tuple(sorted(e)) for e in w.reshape(-1,2)}) for w in truth])
  np.savez_compressed(OUT/f'graphs_V{V}_edges{edges}.npz',indices=idx.numpy(),labels=lab.numpy(),true_concepts=truth,distinct_edges=distinct)
  for label in [0,1]:
   d=distinct[lab.numpy()==label];density.append(dict(V=V,edges=edges,label=label,n=len(d),mean_distinct=float(d.mean()),min_distinct=int(d.min()),max_distinct=int(d.max())))
  datasets[edges]=(idx,lab,truth)
 for r in [r for r in manifest['runs'] if r['V']==V]:
  key=f"V{V}_{r['method']}_K{r['K']}_M{r['M']}_seed{r['seed']}"
  source=ROOT/'results'/f'{key}_clean.npz'
  clean=np.load(source);cp=clean['concept_probs'];mapping=clean['mapping'];assert cp.shape==(10000,V)
  for edges,(idx,lab,truth) in datasets.items():
   gt.M_EDGES=edges
   world=cp.argmax(-1)[idx.numpy()]
   pred=gt.connected(torch.tensor(world)).long().numpy()
   assert np.array_equal(pred,connected_numpy(world,V))
   target=PRED/f'{key}_edges{edges}.npz'
   np.savez_compressed(target,pred_label=pred,pred_concepts=world,aligned_concepts=mapping[world],mapping=mapping)
   z=np.load(target);acc=float((z['pred_label']==lab.numpy()).mean())
   row={k:r[k] for k in ['V','method','K','M','seed']};row.update(edges=edges,task_accuracy=acc,concept_accuracy=float((z['aligned_concepts']==truth).mean()),positive_accuracy=float((z['pred_label'][lab.numpy()==1]==1).mean()),negative_accuracy=float((z['pred_label'][lab.numpy()==0]==0).mean()),source=str(source.relative_to(ROOT)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
   rows.append(row)
  print(key,'complete',flush=True)
  (OUT/'metrics.json').write_text(json.dumps(rows,indent=2))
(OUT/'density.json').write_text(json.dumps(density,indent=2))
assert len(rows)==800
print('COMPLETE: 160 models, 800 evaluations; independent graph/prediction checks passed',flush=True)
