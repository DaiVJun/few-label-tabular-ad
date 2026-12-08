"""Inspect benchmark source arrays and exact official sampling eligibility before any model scores."""
from pathlib import Path
import json,csv
import numpy as np
from sklearn.model_selection import train_test_split
A=Path(__file__).resolve().parents[1];ROOT=A.parents[1]
rows=[];sampling=[]
for r in json.loads((A/'sources/adbench/download-receipts.json').read_text()):
 with np.load(ROOT/r['raw_path'],allow_pickle=False) as f:x,y=f['X'],f['y'].ravel().astype(int)
 assert x.ndim==2 and x.shape[0]==len(y) and set(np.unique(y))=={0,1}
 row={**r,'rows':len(y),'columns':x.shape[1],'anomalies':int(y.sum()),'finite':bool(np.isfinite(x).all())};rows.append(row)
 for seed in [1,2,3]:
  rng=np.random.RandomState(seed);ids=np.arange(len(y))
  if len(y)<1000:ids=rng.choice(ids,1000,replace=True)
  elif len(y)>10000:ids=rng.choice(ids,10000,replace=False)
  tr,te=train_test_split(ids,test_size=.3,stratify=y[ids],random_state=rng)
  shared=np.intersect1d(tr,te)
  sampling.append({'dataset':r['dataset'],'seed':seed,'sample_rows':len(ids),'context_rows':len(tr),'query_rows':len(te),'context_anomalies':int(y[tr].sum()),'query_anomalies':int(y[te].sum()),'unique_context_anomalies':len(np.unique(tr[y[tr]==1])),'shared_original_rows':len(shared),'eligible20a':len(np.unique(tr[y[tr]==1]))>=20})
(A/'evidence/adbench-source-inspection.json').write_text(json.dumps(rows,indent=2)+'\n')
with (A/'results/official-protocol-eligibility.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=sampling[0]);w.writeheader();w.writerows(sampling)
for r in rows:print(r['dataset'],r['rows'],r['columns'],r['anomalies'],r['finite'])
print('INELIGIBLE')
for r in sampling:
 if not r['eligible20a']:print(r)
print('DUPLICATE_SPLIT_COUNTS')
for r in sampling:
 if r['shared_original_rows']:print(r)
