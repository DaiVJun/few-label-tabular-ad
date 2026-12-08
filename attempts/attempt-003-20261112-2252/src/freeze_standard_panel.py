"""Freeze qualified standard data versions before model evaluation; never overwrite a frozen task."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
A=Path(__file__).resolve().parents[1];ROOT=A.parents[1]
EXCLUDED={'wine':'Only10 original anomalies; cannot provide20 distinct givenA. User excludes.',
 'fraud':'ADBench default10000 samples gives11/10/9 train anomalies for seeds1/2/3. User excludes rather than enlarge sample or lowerA.',
 'pima':'Official default duplicates768 rows to1000 before split;141/151/149 original records cross context/query. User excludes unsuitable versions rather than alter sampling.',
 'abalone':'NPT-AD published4177x9/29 anomalies conflicts with pinned loader actual1921x8/30; ring1 collision and class filtering. No unverified correction/version substitution.'}
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--seeds',type=int,nargs='+',default=[1,2,3]);parser.add_argument('--panel-name',default='standard');args=parser.parse_args()
 assert not (A/'configs'/(args.panel_name+'-panel.json')).exists(),'Never replace a frozen panel'
 sources=[r for r in json.loads((A/'sources/adbench/download-receipts.json').read_text()) if r['dataset'] not in EXCLUDED]
 for r in json.loads((A/'sources/jmlr-benchmark/download-receipts.json').read_text()):sources.append({**r,'benchmark':'jmlr2024'})
 tasks=[];checks=[];registry=json.loads((ROOT/'benchmarks/registry.json').read_text())
 for seed in args.seeds:
  protocol=f'standard-ad-20a-s{seed}-v1';folder=ROOT/'benchmarks'/protocol
  assert not folder.exists(),f'Frozen protocol already exists: {protocol}'
  entries={};cases=[]
  for source in sources:
   n=source['dataset']
   with np.load(ROOT/source['raw_path'],allow_pickle=False) as f:x,y=f['X'],f['y'].ravel().astype(int)
   rng=np.random.RandomState(seed);ids=np.arange(len(y))
   if len(ids)>10000:ids=rng.choice(ids,10000,replace=False)
   # ADBench-qualified sources are all>=1000. JMLR supplies natural452-row Arrhythmia.
   tr,te=train_test_split(ids,test_size=.3,stratify=y[ids],random_state=rng)
   assert not len(np.intersect1d(tr,te))
   known=rng.choice(np.flatnonzero(y[tr]==1),20,replace=False)
   assert len(np.unique(tr[known]))==20 and set(np.unique(y[te]))=={0,1}
   scaler=MinMaxScaler().fit(x[tr]);context,query=scaler.transform(x[tr]),scaler.transform(x[te])
   assert np.isfinite(context).all() and np.isfinite(query).all()
   out=ROOT/'artifacts/data/frozen'/protocol/n;out.mkdir(parents=True,exist_ok=False)
   np.savez_compressed(out/'features.npz',context=context,query=query)
   np.savez_compressed(out/'evaluation_only.npz',train_y=y[tr],test_y=y[te],train_type=y[tr],test_type=y[te],context_original_rows=tr,query_original_rows=te)
   entries[n]={'features':str((out/'features.npz').relative_to(ROOT)),'evaluation':str((out/'evaluation_only.npz').relative_to(ROOT)),'context_rows':len(tr),'query_rows':len(te),'columns':x.shape[1],
    'origin':{**source,'raw_rows':len(y),'split_seed':seed,'test_size':.3,'sampling':'RandomState(seed),uniform without replacement cap10000; natural rows below1000 only for JMLR source','preprocessing':'context-only MinMax[0,1]; public baselines retain their own frozen native transforms','source_types':'binary released labels; no invented anomaly subtypes'}}
   case={'id':f'{n}-s{seed}-a01','dataset':n,'known_a':known.tolist()};cases.append(case)
   tasks.append({'protocol':protocol,'dataset':n,'seed':seed,'case':case['id']})
   checks.append({'dataset':n,'seed':seed,'raw_rows':len(y),'raw_columns':x.shape[1],'raw_anomalies':int(y.sum()),'context_rows':len(tr),'query_rows':len(te),'context_anomalies':int(y[tr].sum()),'query_anomalies':int(y[te].sum()),'given_A':20,'confirmed_N':0,'shared_original_rows':0})
  folder.mkdir();(folder/'manifest.json').write_text(json.dumps({'schema_version':1,'protocol':protocol,'description':'Qualified standard source versions,70/30 stratified,three independent split/A seeds,20A+U0N. ADBench source version first; JMLR fallback for uncovered sources. No generated duplicates. Not original benchmark method-score replication.','datasets':entries},indent=2)+'\n')
  (folder/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
  registry['protocols'].append({'id':protocol,'manifest':str((folder/'manifest.json').relative_to(ROOT)),'datasets':len(entries),'cases':len(cases)})
 registry['physical_frozen_tables']+=len(tasks)
 (ROOT/'benchmarks/registry.json').write_text(json.dumps(registry,indent=2)+'\n')
 methods=['tabicl','tabicl-16','tabpfn3','iclad-port-20a','deep-sad','tactic-noisy','rosas','extra-trees','lightgbm','isolation-forest','lof']
 config={'status':'frozen-before-model-scoring','source_base_commit':'original-revision-omitted','seeds':args.seeds,'datasets':[r['dataset'] for r in sources],'tasks':tasks,'baseline_methods':methods,'excluded':EXCLUDED,
  'primary_metric':'query average_precision_score; source mean over three seeds, then source-equally-weighted','secondary_metrics':['auroc','per-source wins and losses','paired per-task deltas'],'selection_scope':('All initial three seeds are development for improvement.' if args.panel_name=='standard' else 'Repeat-seed confirmation;do not open performance until method frozen;not independent new sources. No choice using these target labels outside each20A.'),'budget':'User explicitly imposes no compute/time limit. Each worker batch has a bounded process timeout; candidate batches declared before evaluation.'}
 (A/'configs'/(args.panel_name+'-panel.json')).write_text(json.dumps(config,indent=2)+'\n')
 (A/'evidence'/(args.panel_name+'-data-checks.json')).write_text(json.dumps(checks,indent=2)+'\n')
 with (A/'results'/(args.panel_name+'-data-summary.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=checks[0]);w.writeheader();w.writerows(checks)
 print('FROZEN',len(sources),'sources',len(tasks),'tasks',config['datasets'])
