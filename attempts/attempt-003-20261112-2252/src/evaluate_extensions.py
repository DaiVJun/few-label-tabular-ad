"""Separate-process evaluation of sealed improvement/control batches; no scorer imports."""
import argparse,json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from scipy.stats import binomtest
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,load_cases,project_path
parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['reference','fusion-controls','cross-teacher','joint-controls','all'],default='all');args=parser.parse_args()
cfg=json.loads((PROJECT/'configs/standard-panel.json').read_text())
stages={'reference':('positive-reference','positive-reference-batch.json'),'fusion-controls':('fusion-controls','fusion-controls.json'),'cross-teacher':('cross-teacher','cross-teacher-batch.json'),'joint-controls':('joint-controls','joint-controls.json')}
selected=stages if args.stage=='all' else {args.stage:stages[args.stage]}
sealed=[]
for stage,(folder,recipefile) in selected.items():
 recipe=json.loads((PROJECT/'configs'/recipefile).read_text())
 for task in cfg['tasks']:
  p,n=task['protocol'],task['dataset'];out=RUNS/folder/p/n;case=load_cases(p,n)[0]
  r=json.loads((out/'receipt.json').read_text());assert r['task']==task and r['case']==case and r['config']==recipe and r['evaluation_read'] is False
  with np.load(out/'scores.npz',allow_pickle=False) as f:v={k:f[k] for k in f.files if k not in ['native','native-plus-tc']}
  assert all(s.shape==(dataset(p,n)['query_rows'],) and np.isfinite(s).all() for s in v.values())
  sealed.append((stage,task,v,r))
# Every requested score exists and has the exact registered identity before hidden truth opens.
rows=[];diagnostics=[]
for stage,task,v,r in sealed:
 p,n=task['protocol'],task['dataset'];entry=dataset(p,n);known=np.array(load_cases(p,n)[0]['known_a'])
 with np.load(project_path(entry['evaluation']),allow_pickle=False) as f:y,cy=f['test_y'],f['train_y']
 for m,s in v.items():rows.append({**task,'method':m,'global_ap':average_precision_score(y,s),'auroc':roc_auc_score(y,s)})
 if stage=='reference':
  with np.load(RUNS/'positive-reference'/p/n/'teachers.npz',allow_pickle=False) as f:w=f['weight'];hard=f['hard']
  u=np.ones(len(cy),dtype=bool);u[known]=False
  diagnostics.append({**task,'c':r['c'],'U_weight_mean':r['U_weight_mean'],'U_contamination':float(cy[u].mean()),'weight_mass_on_actual_anomalies':float((w*cy).sum()/max(1e-12,w.sum())),'hard_precision':float(cy[hard].mean()),'selected_fraction':float((w[u]>=.5).mean())})
initial=pd.read_csv(PROJECT/'results/initial/by-case.csv')
d=pd.concat([initial,pd.DataFrame(rows)],ignore_index=True);assert not d.duplicated(['case','method']).any()
result=PROJECT/'results'/('combined' if args.stage=='all' else args.stage);result.mkdir(exist_ok=True)
d.to_csv(result/'by-case.csv',index=False)
s=d.groupby(['dataset','method'],as_index=False)[['global_ap','auroc']].mean();s.to_csv(result/'by-source.csv',index=False)
w=s.pivot(index='dataset',columns='method',values='global_ap');assert len(w)==len(cfg['datasets']) and not w.isna().any().any()
rng=np.random.default_rng(20261112);boot=rng.integers(len(w),size=(20000,len(w)));records=[]
refs=['native-pair','original-plus-tc','tabicl','tabicl-16','tabpfn3']
for m in ['support-ensemble','pair-tc8-pfn8','pair-tc12-pfn4','joint-support-ensemble','pair-tc12-pfn8','joint-tc-support-ensemble']:
 if m in w:refs.append(m)
for cand in w:
 for ref in refs:
  if cand==ref:continue
  delta=(w[cand]-w[ref]).to_numpy();samples=delta[boot].mean(1);win=int((delta>1e-9).sum());loss=int((delta<-1e-9).sum())
  records.append({'candidate':cand,'reference':ref,'sources':len(w),'wins':win,'ties':len(w)-win-loss,'mean_delta_ap':delta.mean(),'median_delta_ap':np.median(delta),'worst_delta_ap':delta.min(),'bootstrap95_low':np.quantile(samples,.025),'bootstrap95_high':np.quantile(samples,.975),'sign_p':binomtest(win,win+loss,.5,alternative='greater').pvalue if win+loss else 1.})
c=pd.DataFrame(records);c.to_csv(result/'comparisons.csv',index=False)
s.groupby('method')[['global_ap','auroc']].mean().sort_values('global_ap',ascending=False).to_csv(result/'means.csv')
if diagnostics:pd.DataFrame(diagnostics).to_csv(result/'reference-diagnostics.csv',index=False)
print(c[(c.reference=='native-pair')].sort_values('mean_delta_ap',ascending=False).round(6).to_string(index=False))
print('EVALUATED',args.stage,len(sealed),'sealed batch tasks',flush=True)
