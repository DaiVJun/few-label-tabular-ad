"""Evaluate the constrained negative-withdrawal batch on observed seeds1-6."""
import json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from scipy.stats import binomtest
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,load_cases,project_path
from src.baselines.run import load_scores
cfg=json.loads((PROJECT/'configs/expanded-development-panel.json').read_text());recipe=json.loads((PROJECT/'configs/conservative-vote-batch.json').read_text());sealed=[]
for task in cfg['tasks']:
 p,n=task['protocol'],task['dataset'];out=RUNS/'conservative-development'/p/n;case=load_cases(p,n)[0]
 receipt=json.loads((out/'receipt.json').read_text());assert receipt['task']==task and receipt['case']==case and receipt['config']==recipe and receipt['evaluation_read'] is False
 with np.load(out/'scores.npz',allow_pickle=False) as f:v={k:f[k] for k in f.files}
 for m in cfg['baseline_methods']:
  z=load_scores(p,n,m);v[m]=z[0] if z.ndim==2 else z
 origin=RUNS/('initial' if task['seed']<=3 else 'confirmation')/p/n;r=json.loads((origin/'receipt.json').read_text());assert r['task']==task and r['case']==case
 with np.load(origin/'scores.npz',allow_pickle=False) as f:v['original-plus-tc']=f['original-plus-tc']
 origin=RUNS/('cross-teacher' if task['seed']<=3 else 'confirmation')/p/n;r=json.loads((origin/'receipt.json').read_text());assert r['task']==task and r['case']==case
 with np.load(origin/'scores.npz',allow_pickle=False) as f:v['pair-tc12-pfn8']=f['pair-tc12-pfn8']
 assert all(s.shape==(dataset(p,n)['query_rows'],) and np.isfinite(s).all() for s in v.values());sealed.append((task,v))
rows=[]
for task,v in sealed:
 p,n=task['protocol'],task['dataset']
 with np.load(project_path(dataset(p,n)['evaluation']),allow_pickle=False) as f:y=f['test_y']
 for m,s in v.items():rows.append({**task,'method':m,'global_ap':average_precision_score(y,s),'auroc':roc_auc_score(y,s)})
result=PROJECT/'results/conservative-development';result.mkdir(exist_ok=True)
d=pd.DataFrame(rows);d.to_csv(result/'by-case.csv',index=False);s=d.groupby(['dataset','method'],as_index=False)[['global_ap','auroc']].mean();s.to_csv(result/'by-source.csv',index=False);s.groupby('method')[['global_ap','auroc']].mean().sort_values('global_ap',ascending=False).to_csv(result/'means.csv')
w=s.pivot(index='dataset',columns='method',values='global_ap');w['strong-native-envelope']=w[['tabicl','tabicl-16','tabpfn3']].max(1)
rng=np.random.default_rng(20261113);boot=rng.integers(len(w),size=(20000,len(w)));records=[]
for cand in ['no-outlier-plus-tc','conditional-outlier-plus-tc','hard-outlier-plus-tc']:
 for ref in ['native-pair','no-outlier-plus-tc','hard-outlier-plus-tc','random-conditional-outlier-plus-tc','uniform-conditional-outlier-plus-tc','pair-tc12-pfn8','tabicl','tabicl-16','tabpfn3','original-plus-tc','strong-native-envelope']:
  if cand==ref:continue
  delta=(w[cand]-w[ref]).to_numpy();samples=delta[boot].mean(1);win=int((delta>1e-9).sum());loss=int((delta<-1e-9).sum())
  records.append({'candidate':cand,'reference':ref,'sources':len(w),'wins':win,'ties':len(w)-win-loss,'mean_delta_ap':delta.mean(),'median_delta_ap':np.median(delta),'worst_delta_ap':delta.min(),'bootstrap95_low':np.quantile(samples,.025),'bootstrap95_high':np.quantile(samples,.975),'sign_p':binomtest(win,win+loss,.5,alternative='greater').pvalue if win+loss else 1.})
c=pd.DataFrame(records);c.to_csv(result/'comparisons.csv',index=False)
blocks=[]
for name,seeds in [('observed1-3',[1,2,3]),('observed4-6',[4,5,6])]:
 z=d[d.seed.isin(seeds)].groupby(['dataset','method']).global_ap.mean().unstack()
 for cand in ['no-outlier-plus-tc','conditional-outlier-plus-tc','hard-outlier-plus-tc']:
  delta=z[cand]-z['native-pair'];blocks.append({'observed_block':name,'candidate':cand,'wins':int((delta>1e-9).sum()),'ties':int((delta.abs()<=1e-9).sum()),'mean_delta_ap':delta.mean(),'worst_delta_ap':delta.min()})
pd.DataFrame(blocks).to_csv(result/'observed-blocks.csv',index=False)
print(c[c.reference=='native-pair'].round(6).to_string(index=False));print(pd.DataFrame(blocks).round(6).to_string(index=False));print(c[c.candidate=='conditional-outlier-plus-tc'].round(6).to_string(index=False));print('OBSERVED_DEVELOPMENT_EVALUATED',len(sealed),flush=True)
