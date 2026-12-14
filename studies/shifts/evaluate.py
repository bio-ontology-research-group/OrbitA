"""Frozen paper-checkpoint OOD evaluation; see DATASETS.md for inputs."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='1'
import sys,json,pathlib,hashlib
import numpy as np
import torch
from torchvision.datasets import MNIST
from torchvision.transforms.functional import gaussian_blur
from scipy.optimize import linear_sum_assignment
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'method'))
import graph_train as gt
from groupavg_rloo import CNN,MNIST_ROOT
torch.set_num_threads(4)
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
assert torch.cuda.is_available()
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
manifest=json.loads((ROOT/'manifest.json').read_text())
for r in manifest['runs']:
 for f in r['files']:
  p=ROOT/'checkpoints'/f['path']
  assert hashlib.sha256(p.read_bytes()).hexdigest()==f['sha256'],p
train=MNIST(MNIST_ROOT,train=True,download=False);test=MNIST(MNIST_ROOT,train=False,download=False)
x=test.data.float().unsqueeze(1)/255
noise=torch.randn(x.shape,generator=torch.Generator().manual_seed(20261028))
conditions={'clean':x,'blur_0.5':gaussian_blur(x,[9,9],[.5,.5]),'blur_1.0':gaussian_blur(x,[9,9],[1.,1.]),'noise_0.05':(x+.05*noise).clamp(0,1),'noise_0.10':(x+.10*noise).clamp(0,1)}
torch.save({'seed':20261028,'images':conditions},OUT/'corrupted_images.pt')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(5,10,figsize=(10,5))
for i,(name,xx) in enumerate(conditions.items()):
 for j in range(10):
  axes[i,j].imshow(xx[j,0],cmap='gray',vmin=0,vmax=1);axes[i,j].axis('off')
 axes[i,0].set_title(name,fontsize=7)
fig.tight_layout();fig.savefig(OUT/'corruption_preview.png');plt.close(fig)
@torch.inference_mode()
def predict(model,raw):
 return torch.cat([model(((b-.1307)/.3081).cuda()).softmax(-1).cpu() for b in raw.split(512)])
rows=[]
for V in [6,10]:
 gt.V=V;gt.M_EDGES=7 if V==6 else 12
 idx,labels=gt.gen_conn_sets(test.targets,4000,424242)
 truth=test.targets[idx].numpy()
 np.savez_compressed(OUT/f'graphs_V{V}.npz',indices=idx.numpy(),labels=labels.numpy(),true_concepts=truth)
 mask=train.targets[50000:]<V
 valraw=train.data[50000:][mask].float().unsqueeze(1)/255
 valtruth=train.targets[50000:][mask].numpy()
 for r in [r for r in manifest['runs'] if r['V']==V]:
  key=f"V{V}_{r['method']}_K{r['K']}_M{r['M']}_seed{r['seed']}"
  model=CNN(V).cuda().eval();model.load_state_dict(torch.load(ROOT/'checkpoints'/r['files'][0]['path'],map_location='cpu',weights_only=True))
  vp=predict(model,valraw).argmax(-1).numpy();conf=np.zeros((V,V),dtype=int);np.add.at(conf,(vp,valtruth),1)
  a,b=linear_sum_assignment(-conf);mapping=np.zeros(V,dtype=int);mapping[a]=b
  archived=np.load(ROOT/'checkpoints'/r['files'][1]['path'])
  assert np.array_equal(archived['true_concepts'],truth),key
  assert np.array_equal(archived['true_label'],labels.numpy()),key
  for name,raw in conditions.items():
   cp=predict(model,raw);world=cp.argmax(-1)[idx]
   pred=gt.connected(world).long().numpy()
   delta=None
   if name=='clean':
    delta=float(np.max(np.abs(cp[idx].numpy()-archived['concept_probs'].astype(np.float32))))
    assert delta<=.0006,(key,'probabilities',delta)
    assert np.array_equal(pred,archived['pred_label']),(key,'task prediction mismatch',int((pred!=archived['pred_label']).sum()))
   np.savez_compressed(OUT/f'{key}_{name}.npz',concept_probs=cp.numpy(),pred_label=pred,mapping=mapping,aligned_concepts=mapping[world.numpy()])
   saved=np.load(OUT/f'{key}_{name}.npz')
   row={k:r[k] for k in ['V','method','K','M','seed']};row.update(condition=name,task_accuracy=float((saved['pred_label']==labels.numpy()).mean()),concept_accuracy=float((saved['aligned_concepts']==truth).mean()),clean_max_probability_error=delta)
   rows.append(row)
  (OUT/'metrics.json').write_text(json.dumps(rows,indent=2))
  print(key,'complete',flush=True)
print('ALL 160 CHECKPOINTS COMPLETE',flush=True)
