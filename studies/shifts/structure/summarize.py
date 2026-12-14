import pathlib,json,numpy as np
p=pathlib.Path(__file__).resolve().parent
rows=json.loads((p/'metrics.json').read_text());assert len(rows)==800
for r in rows:
 key=f"V{r['V']}_{r['method']}_K{r['K']}_M{r['M']}_seed{r['seed']}_edges{r['edges']}"
 z=np.load(p/'predictions'/f'{key}.npz');g=np.load(p/f"graphs_V{r['V']}_edges{r['edges']}.npz")
 assert r['task_accuracy']==float((z['pred_label']==g['labels']).mean())
 assert r['concept_accuracy']==float((z['aligned_concepts']==g['true_concepts']).mean())
lines=['# Graph edge-count shift results','', 'Task accuracy (%), mean ± sample SD over16 training seeds. Each column uses4000 balanced graphs. Original-count controls use fresh graphs; archived paper test scores are not these control scores.','']
for V,counts in [(6,[5,6,7,9,10]),(10,[9,10,12,16,20])]:
 lines += [f'## V{V}', '', '| Method | K | '+' | '.join(f'{e} edges'+(' (control)' if e in [7,12] else '') for e in counts)+' |','|---|---|'+'---|'*5]
 for method,K in [('orbit',16),('rloo',16),('indecater',16),('rloo',256),('indecater',256)]:
  vals=[]
  for e in counts:
   a=np.array([r['task_accuracy'] for r in rows if (r['V'],r['method'],r['K'],r['edges'])==(V,method,K,e)])*100
   assert len(a)==16
   vals.append(f'{a.mean():.2f} ± {a.std(ddof=1):.2f}')
  lines.append('| '+' | '.join([method,str(K)]+vals)+' |')
 lines.append('')
lines+=['## Distinct edges','', '| V | Listed edges | Disconnected mean distinct | Connected mean distinct |','|---|---|---|---|']
d=json.loads((p/'density.json').read_text())
for V,counts in [(6,[5,6,7,9,10]),(10,[9,10,12,16,20])]:
 for e in counts:
  v=[next(r['mean_distinct'] for r in d if (r['V'],r['edges'],r['label'])==(V,e,l)) for l in [0,1]]
  lines.append(f'| {V} | {e} | {v[0]:.2f} | {v[1]:.2f} |')
lines+=['','All800 prediction files independently rechecked against saved labels. All graph labels and predicted connectivity outputs were additionally verified by independent graph traversal during evaluation.','', 'This tests changed edge counts and hence query length with the same digit domain and label-generation family. Concept probabilities are fixed across settings. It does not test unseen visual concepts or arbitrary topology generalization.']
(p/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
