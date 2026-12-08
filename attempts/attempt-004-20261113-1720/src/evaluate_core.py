"""Independent evaluation and paired role attribution;all targettruth opens only here."""
import argparse,json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from scipy.stats import binomtest
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,load_cases,project_path
from src.baselines.run import load_scores
parser=argparse.ArgumentParser();parser.add_argument('--include-zeroa',action='store_true');args=parser.parse_args()
cfg=json.loads((PROJECT/'configs/panel.json').read_text());recipes={k:json.loads((PROJECT/'configs'/f).read_text()) for k,f in [('core','core-experiments.json'),('diagnostics','diagnostics.json')]};sealed=[]
if args.include_zeroa:recipes['zeroa-fusions']=json.loads((PROJECT/'configs/zeroa-experiments.json').read_text())
for task in cfg['tasks']:
 p,n=task['protocol'],task['dataset'];case=load_cases(p,n)[0];v={};diags=[]
 for stage,recipe in recipes.items():
  out=RUNS/stage/p/n;receipt=json.loads((out/'receipt.json').read_text());assert receipt['task']==task and receipt['case']==case and receipt['config']==recipe and receipt['evaluation_read'] is False
  with np.load(out/'scores.npz',allow_pickle=False) as f:v.update({k:f[k] for k in f.files})
  if stage=='diagnostics':diags=receipt['records']
 for m in cfg['baseline_methods']:
  z=load_scores(p,n,m);v['baseline-'+m]=z[0] if z.ndim==2 else z
 assert all(z.shape==(dataset(p,n)['query_rows'],) and np.isfinite(z).all() for z in v.values())
 sealed.append((task,v,diags))
rows=[];score_diagnostics=[];teacher_rows=[];pair_rows=[];ap_rows=[]

def ap_contributions(y,s):
 order=np.argsort(s,kind='stable');sorted_s=s[order];positive_cum=np.r_[0,np.cumsum(y[order])];at=np.searchsorted(sorted_s,s[y==1],side='left');v=(y.sum()-positive_cum[at])/(len(y)-at)
 assert abs(v.mean()-average_precision_score(y,s))<1e-12
 return v

def pair_diagnostics(y,s,teacher):
 anchors=['tc8','tc4','pfn4','pfn8','pfn4-seed08','teacher-query']+(['zeroa-pfn'] if args.include_zeroa else [])
 prefix=teacher+'-r4-';names=['native-pfn4','native-pfn8','native-tc8',teacher+'-teacher-query',prefix+'only',prefix+'tc8',prefix+'tc4',prefix+'pfn4',prefix+'pfn8',prefix+'pfn4-seed08',prefix+'teacher-query']+([prefix+'zeroa-pfn'] if args.include_zeroa else [])
 pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);totals={}
 for offset in range(0,len(pos),64):
  ids=pos[offset:offset+64];good={k:s[k][ids,None]>s[k][None,neg] for k in names};p=good['native-pfn4'];r=good[prefix+'only'];t=good[teacher+'-teacher-query'];wrong={k:s[k][ids,None]<s[k][None,neg] for k in ['native-pfn4',prefix+'only',teacher+'-teacher-query']};groups={'readout-new-errors':p&~r,'both-PFN-not-correct':~p&~r,'lost-teacher-ordering':t&~r,'nativePFN-teacher-readout-not-correct':~p&~t&~r,'readout-correct':r,'both-PFN-strictly-reversed':wrong['native-pfn4']&wrong[prefix+'only'],'nativePFN-teacher-readout-strictly-reversed':wrong['native-pfn4']&wrong[teacher+'-teacher-query']&wrong[prefix+'only']}
  for group,mask in groups.items():
   for anchor in anchors:
    key=(group,anchor);record=totals.setdefault(key,[0,0]);record[0]+=int(mask.sum());record[1]+=int((mask&good[prefix+anchor]).sum())
 return [{'teacher':teacher,'group':g,'anchor':a,'group_pairs':v[0],'fusion_correct_pairs':v[1],'fraction_all_pairs':v[0]/(len(pos)*len(neg)),'fusion_correct_fraction_all_pairs':v[1]/(len(pos)*len(neg)),'fusion_correct_fraction_in_group':v[1]/v[0] if v[0] else np.nan} for (g,a),v in totals.items()]

for task,v,diags in sealed:
 p,n=task['protocol'],task['dataset'];entry=dataset(p,n);known=np.array(load_cases(p,n)[0]['known_a'])
 with np.load(project_path(entry['evaluation']),allow_pickle=False) as f:y,cy=f['test_y'],f['train_y']
 assert cy[known].sum()==20
 for name,s in v.items():rows.append({**task,'method':name,'global_ap':average_precision_score(y,s),'auroc':roc_auc_score(y,s)})
 score_diagnostics.extend({**task,**r} for r in diags)
 with np.load(RUNS/'core'/p/n/'teachers.npz',allow_pickle=False) as f:
  for teacher in ['tc2','pfn2','pfn4']:
   w=f[teacher+'-weight'];mask=f[teacher+'-positive']>0;u=np.ones(len(cy),dtype=bool);u[known]=False
   teacher_rows.append({**task,'teacher':teacher,'selected_fraction':float(mask[u].mean()),'selected_precision':float(cy[mask].mean()) if mask.any() else np.nan,'mean_U_weight':float(w[u].mean()),'true_U_prevalence':float(cy[u].mean())})
 for teacher in ['tc2','pfn2']:
  pair_rows.extend({**task,**r} for r in pair_diagnostics(y,v,teacher));prefix=teacher+'-r4-';readout=ap_contributions(y,v[prefix+'only']);native=ap_contributions(y,v['native-pfn4']);t=ap_contributions(y,v[teacher+'-teacher-query']);partitions={'native-PFN-harmed':readout<native-1e-12,'teacher-signal-lost':readout<t-1e-12}
  for anchor in ['tc8','tc4','pfn4','pfn8','pfn4-seed08','teacher-query']+(['zeroa-pfn'] if args.include_zeroa else []):
   fused=ap_contributions(y,v[prefix+anchor]);gain=fused-readout
   for partition,mask in partitions.items():
    for group,z in [('yes',mask),('no',~mask)]:ap_rows.append({**task,'teacher':teacher,'anchor':anchor,'partition':partition,'group':group,'positive_queries':int(z.sum()),'fraction_positives':float(z.mean()),'AP_gain_contribution':float(gain[z].sum()/len(gain))})
result=PROJECT/'results'/('complete' if args.include_zeroa else 'core');result.mkdir(exist_ok=True)
d=pd.DataFrame(rows);d.to_csv(result/'by-case.csv',index=False);s=d.groupby(['dataset','method'],as_index=False)[['global_ap','auroc']].mean();s.to_csv(result/'by-source.csv',index=False);s.groupby('method')[['global_ap','auroc']].mean().to_csv(result/'means.csv')
for filename,data in [('score-diagnostics',score_diagnostics),('teacher-diagnostics',teacher_rows),('pair-diagnostics',pair_rows),('ap-decomposition',ap_rows)]:
 table=pd.DataFrame(data);table.to_csv(result/(filename+'-by-case.csv'),index=False)
 keys=[x for x in table.columns if x not in ['protocol','seed','case','dataset'] and (x=='members' or not pd.api.types.is_numeric_dtype(table[x]))]
 table.drop(columns=['seed']).groupby(['dataset']+keys,as_index=False).mean(numeric_only=True).to_csv(result/(filename+'-by-source.csv'),index=False)
w=s.pivot(index='dataset',columns='method',values='global_ap');rng=np.random.default_rng(20261113);boot=rng.integers(len(w),size=(20000,len(w)));comparisons=[]
refs=['tc2-r4-tc8','native-pair','native-pfn4']
for teacher in ['tc2','pfn2','pfn4']:
 for m in [4,8]:refs.append(teacher+'-r'+str(m)+'-only')
for candidate in w:
 for ref in refs:
  if candidate==ref:continue
  delta=(w[candidate]-w[ref]).to_numpy();samples=delta[boot].mean(1);win=int((delta>1e-9).sum());loss=int((delta<-1e-9).sum());comparisons.append({'candidate':candidate,'reference':ref,'sources':len(w),'wins':win,'ties':len(w)-win-loss,'mean_delta_ap':delta.mean(),'median_delta_ap':np.median(delta),'worst_delta_ap':delta.min(),'bootstrap95_low':np.quantile(samples,.025),'bootstrap95_high':np.quantile(samples,.975),'sign_p':binomtest(win,win+loss,.5,alternative='greater').pvalue if win+loss else 1.})
c=pd.DataFrame(comparisons);c.to_csv(result/'comparisons.csv',index=False)
matrix=[]
for teacher in ['tc2','pfn2','pfn4']:
 for m in [4,8]:
  prefix=teacher+'-r'+str(m)+'-';record={'teacher':teacher,'readout_members':m}
  for anchor in ['only','tc8','tc4','pfn4','pfn8','pfn4-seed08','teacher-query','half-V']+(['zeroa-pfn','zeroa-pfn-rank','zeroa-pfn-qmap'] if args.include_zeroa else []):
   record[anchor]=float(w[prefix+anchor].mean())
  matrix.append(record)
pd.DataFrame(matrix).to_csv(result/'role-matrix.csv',index=False)
# The marginal-only TC anchor is a monotone function of readout and cannot add ranking.
for teacher in ['tc2','pfn2','pfn4']:
 for m in [4,8]:assert np.max(np.abs(w[teacher+'-r'+str(m)+'-only']-w[teacher+'-r'+str(m)+'-tc-marginal-only']))<1e-12
print(pd.DataFrame(matrix).round(6).to_string(index=False));print(c[(c.reference=='tc2-r4-tc8') & c.candidate.str.contains('^(tc2|pfn2|pfn4)-r[48]-(only|tc8|pfn4|pfn8|half-V)$',regex=True)].round(6).to_string(index=False));print('EVALUATED',result,len(cfg['tasks']),flush=True)
