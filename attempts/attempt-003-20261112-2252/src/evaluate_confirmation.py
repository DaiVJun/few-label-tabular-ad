"""Independent confirmation evaluator; exact sealed identities before any truth opens."""
import argparse,json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from scipy.stats import binomtest
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,load_cases,project_path
from src.baselines.run import load_scores
parser=argparse.ArgumentParser();parser.add_argument('--panel',default='configs/repeat-panel.json');parser.add_argument('--selection',default='configs/selected-reference.json');parser.add_argument('--folder',default='confirmation');args=parser.parse_args()
cfg=json.loads((PROJECT/args.panel).read_text());recipe=json.loads((PROJECT/args.selection).read_text());sealed=[]
for task in cfg['tasks']:
 p,n=task['protocol'],task['dataset'];out=RUNS/args.folder/p/n;case=load_cases(p,n)[0]
 receipt=json.loads((out/'receipt.json').read_text());assert receipt['task']==task and receipt['case']==case and receipt['config']==recipe and receipt['evaluation_read'] is False
 assert receipt['native_max_difference']<1e-5 and receipt['teacher_replay_max_difference']<1e-5
 with np.load(out/'scores.npz',allow_pickle=False) as f:v={k:f[k] for k in f.files}
 if args.folder=='final-confirmation':
  extra=RUNS/'final-calibration-controls'/p/n;er=json.loads((extra/'receipt.json').read_text());expected=json.loads((PROJECT/'configs/final-calibration-controls.json').read_text());assert er['task']==task and er['case']==case and er['config']==expected and er['evaluation_read'] is False
  with np.load(extra/'scores.npz',allow_pickle=False) as f:v.update({k:f[k] for k in f.files})
 for m in cfg['baseline_methods']:
  s=load_scores(p,n,m);v[m]=s[0] if s.ndim==2 else s
 assert all(s.shape==(dataset(p,n)['query_rows'],) and np.isfinite(s).all() for s in v.values())
 sealed.append((task,v,receipt))
# Hidden truth remains unopened until all39tasks and all429baseline identities pass.
rows=[];teachers=[]
for task,v,receipt in sealed:
 p,n=task['protocol'],task['dataset'];entry=dataset(p,n);known=np.array(load_cases(p,n)[0]['known_a'])
 with np.load(project_path(entry['evaluation']),allow_pickle=False) as f:y,cy=f['test_y'],f['train_y']
 assert len(known)==20 and cy[known].sum()==20
 for m,s in v.items():rows.append({**task,'method':m,'global_ap':average_precision_score(y,s),'auroc':roc_auc_score(y,s)})
 with np.load(RUNS/args.folder/p/n/'teachers.npz',allow_pickle=False) as f:w=f['weight'];o=f['outlier_mask']
 u=np.ones(len(cy),dtype=bool);u[known]=False;selected=(w>=.5)&u;only=o&~selected
 teachers.append({**task,'c':receipt['c'],'U_weight_mean':receipt['U_weight_mean'],'U_contamination':float(cy[u].mean()),'selected_rows':int(selected.sum()),'selected_fraction':float(selected[u].mean()),'selected_precision':float(cy[selected].mean()) if selected.any() else np.nan,'selected_recall':float(cy[selected].sum()/max(1,cy[u].sum())),'outlier_only_rows':int(only.sum()),'outlier_only_precision':float(cy[only].mean()) if only.any() else np.nan})
result=PROJECT/'results'/args.folder;result.mkdir(exist_ok=True)
d=pd.DataFrame(rows);d.to_csv(result/'by-case.csv',index=False);s=d.groupby(['dataset','method'],as_index=False)[['global_ap','auroc']].mean();s.to_csv(result/'by-source.csv',index=False);s.groupby('method')[['global_ap','auroc']].mean().sort_values('global_ap',ascending=False).to_csv(result/'means.csv')
pd.DataFrame(teachers).to_csv(result/'teachers-by-case.csv',index=False)
w=s.pivot(index='dataset',columns='method',values='global_ap');w['strong-native-envelope']=w[['tabicl','tabicl-16','tabpfn3']].max(1);w['baseline-envelope']=w[cfg['baseline_methods']].max(1)
primary=recipe.get('selected_method','reference-selective-plus-tc');branch=primary.removesuffix('-plus-tc');refs=['native-pair','original-plus-tc']+cfg['baseline_methods']+['pair-tc8-pfn8','pair-tc12-pfn4','pair-tc12-pfn8','joint-tc-support-ensemble','strong-native-envelope','baseline-envelope','reference-selective-no-outlier-plus-tc','joint-raw-soft-plus-tc','selected-values-permuted-plus-tc']
if recipe.get('is_conservative_confirmation',False):
 refs+=['reference-selective-plus-tc','no-outlier-plus-tc','conditional-outlier-plus-tc','random-conditional-outlier-plus-tc','uniform-conditional-outlier-plus-tc',branch+'-permuted-plus-tc']
if args.folder=='final-confirmation':refs+=['matched-uniform-values-plus-tc','mass-shift-native-plus-tc']
refs=list(dict.fromkeys(refs))
rng=np.random.default_rng(20261112);boot=rng.integers(len(w),size=(20000,len(w)));records=[]
for cand in [primary,'original-plus-tc',branch]:
 for ref in refs:
  if cand==ref:continue
  delta=(w[cand]-w[ref]).to_numpy();samples=delta[boot].mean(1);win=int((delta>1e-9).sum());loss=int((delta<-1e-9).sum())
  records.append({'candidate':cand,'reference':ref,'sources':len(w),'wins':win,'ties':len(w)-win-loss,'mean_delta_ap':delta.mean(),'median_delta_ap':np.median(delta),'worst_delta_ap':delta.min(),'best_delta_ap':delta.max(),'bootstrap95_low':np.quantile(samples,.025),'bootstrap95_high':np.quantile(samples,.975),'sign_p':binomtest(win,win+loss,.5,alternative='greater').pvalue if win+loss else 1.})
c=pd.DataFrame(records);c.to_csv(result/'comparisons.csv',index=False)
a=pd.DataFrame(index=w.index);a['native_TC_AP']=w['tabicl'];a['native_PFN_AP']=w['tabpfn3'];a['native_pair_AP']=w['native-pair'];a['original_full_AP']=w['original-plus-tc'];a['selected_PFN_AP']=w[branch];a['selected_full_AP']=w[primary]
a['fusion_gain_over_TC']=a.native_pair_AP-a.native_TC_AP;a['selected_U_gain_in_fusion']=a.selected_full_AP-a.native_pair_AP;a['original_U_gain_in_fusion']=a.original_full_AP-a.native_pair_AP;a['selected_U_gain_without_fusion']=a.selected_PFN_AP-a.native_PFN_AP;a['selected_interaction']=a.selected_U_gain_in_fusion-a.selected_U_gain_without_fusion
assert np.allclose(a.selected_full_AP-a.native_TC_AP,a.fusion_gain_over_TC+a.selected_U_gain_in_fusion,atol=1e-12,rtol=0)
a.to_csv(result/'attribution-by-source.csv');a.mean().to_csv(result/'attribution-mean.csv',header=['source_equal_mean'])
perseed=[]
for seed,g in d.groupby('seed'):
 z=g.pivot(index='dataset',columns='method',values='global_ap')
 for ref in ['native-pair','original-plus-tc','tabicl','tabicl-16','tabpfn3']:
  delta=z[primary]-z[ref];perseed.append({'seed':seed,'candidate':primary,'reference':ref,'sources':len(z),'wins':int((delta>1e-9).sum()),'ties':int((delta.abs()<=1e-9).sum()),'mean_delta_ap':delta.mean(),'worst_delta_ap':delta.min()})
pd.DataFrame(perseed).to_csv(result/'by-seed-comparisons.csv',index=False)
print(c[c.candidate==primary].round(6).to_string(index=False));print(a.round(6).to_string());print('CONFIRMATION_EVALUATED',len(cfg['datasets']),len(cfg['tasks']),flush=True)
