"""Independent evaluator: verify every sealed prediction before opening any hidden labels."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from scipy.stats import binomtest
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,load_cases,project_path
from src.baselines.run import load_scores
cfg=json.loads((PROJECT/'configs/standard-panel.json').read_text());recipe=json.loads((PROJECT/'configs/initial-experiments.json').read_text())
sealed=[]
# No hidden label access until all method/target identities and predictions pass.
for task in cfg['tasks']:
 p,n=task['protocol'],task['dataset'];out=RUNS/'initial'/p/n;cases=load_cases(p,n)
 receipt=json.loads((out/'receipt.json').read_text());assert receipt['task']==task and receipt['case']==cases[0] and receipt['config']==recipe and receipt['evaluation_read'] is False
 with np.load(out/'scores.npz',allow_pickle=False) as f:v={k:f[k] for k in f.files}
 for m in cfg['baseline_methods']:
  s=load_scores(p,n,m);v[m]=s[0] if s.ndim==2 else s
 shape=(dataset(p,n)['query_rows'],);assert all(x.shape==shape and np.isfinite(x).all() for x in v.values())
 sealed.append((task,v))
rows=[];teachers=[]
for task,v in sealed:
 p,n=task['protocol'],task['dataset'];known=np.asarray(load_cases(p,n)[0]['known_a']);entry=dataset(p,n)
 with np.load(project_path(entry['evaluation']),allow_pickle=False) as f:y,cy=f['test_y'],f['train_y']
 assert len(known)==20 and cy[known].sum()==20
 for m,s in v.items():rows.append({**task,'method':m,'global_ap':average_precision_score(y,s),'auroc':roc_auc_score(y,s)})
 with np.load(RUNS/'initial'/p/n/'teachers.npz',allow_pickle=False) as f:c,o=f['conditional_mask'],f['outlier_mask']
 u=np.ones(len(cy),dtype=bool);u[known]=False;only=o&~c
 teachers.append({**task,'U_rows':int(u.sum()),'U_anomalies':int(cy[u].sum()),'U_contamination':float(cy[u].mean()),'conditional_rows':int(c.sum()),'conditional_true_anomalies':int(cy[c].sum()),'conditional_precision':float(cy[c].mean()),'conditional_recall':float(cy[c].sum()/max(1,cy[u].sum())),'outlier_only_rows':int(only.sum()),'outlier_only_precision':float(cy[only].mean()) if only.any() else np.nan})
result=PROJECT/'results/initial';result.mkdir(exist_ok=True)
d=pd.DataFrame(rows);d.to_csv(result/'by-case.csv',index=False);s=d.groupby(['dataset','method'],as_index=False)[['global_ap','auroc']].mean();s.to_csv(result/'by-source.csv',index=False)
pd.DataFrame(teachers).to_csv(result/'teachers-by-case.csv',index=False)
w=s.pivot(index='dataset',columns='method',values='global_ap');rng=np.random.default_rng(20261112);boot=rng.integers(len(w),size=(20000,len(w)));records=[]
for cand in ['original-plus-tc','original','native-pair','conditional-only-plus-tc','outlier-only-plus-tc']:
 for ref in w:
  if ref==cand:continue
  delta=(w[cand]-w[ref]).to_numpy();samples=delta[boot].mean(1);win=int((delta>1e-9).sum());loss=int((delta<-1e-9).sum())
  records.append({'candidate':cand,'reference':ref,'sources':len(w),'wins':win,'ties':len(w)-win-loss,'mean_delta_ap':delta.mean(),'median_delta_ap':np.median(delta),'bootstrap95_low':np.quantile(samples,.025),'bootstrap95_high':np.quantile(samples,.975),'sign_p':binomtest(win,win+loss,.5,alternative='greater').pvalue if win+loss else 1.})
pd.DataFrame(records).to_csv(result/'comparisons.csv',index=False)
a=pd.DataFrame(index=w.index);a['native_TC_AP']=w['tabicl'];a['native_PFN_AP']=w['tabpfn3'];a['native_pair_AP']=w['native-pair'];a['original_PFN_AP']=w['original'];a['original_full_AP']=w['original-plus-tc']
a['fusion_gain_over_TC']=a['native_pair_AP']-a['native_TC_AP'];a['U_gain_in_fusion']=a['original_full_AP']-a['native_pair_AP'];a['total_gain_over_TC']=a['original_full_AP']-a['native_TC_AP'];a['U_gain_without_fusion']=a['original_PFN_AP']-a['native_PFN_AP'];a['interaction']=a['U_gain_in_fusion']-a['U_gain_without_fusion']
assert np.allclose(a['fusion_gain_over_TC']+a['U_gain_in_fusion'],a['total_gain_over_TC'],rtol=0,atol=1e-12)
a.to_csv(result/'attribution-by-source.csv');a.mean().to_csv(result/'attribution-mean.csv',header=['source_equal_mean'])
print(a.round(6).to_string());print(pd.DataFrame(records).loc[lambda z:(z.candidate=="original-plus-tc") & z.reference.isin(cfg["baseline_methods"])].to_string(index=False))
print('EVALUATED',len(cfg['datasets']),'sources',len(cfg['tasks']),'tasks',len(rows),'measurements')
