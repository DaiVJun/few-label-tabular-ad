"""Frozen role factorial;private outputs only,no evaluation truth access."""
import argparse,json,time,gc
import numpy as np
import torch
from project_paths import PROJECT,RUNS
from support import load_features,load_cases,load_scores,profiles,predict
from teachers import reference
from readout import score_values
from fusions import combine,quantile_match

def run(task):
 p,n=task['protocol'],task['dataset'];out=RUNS/'core'/p/n;recipe=json.loads((PROJECT/'configs/core-experiments.json').read_text());case=load_cases(p,n)[0]
 if (out/'receipt.json').exists():
  r=json.loads((out/'receipt.json').read_text());assert r['task']==task and r['case']==case and r['config']==recipe;return
 start=time.monotonic();x,q=load_features(p,n);a=np.array(case['known_a']);assert len(a)==20
 tc,pfn=[load_scores(p,n,m)[0] for m in ['tabicl','tabpfn3']]
 teachers={s['id']:reference(x,q,a,s['kind'],s['members_per_fold']) for s in recipe['teacher_factors']}
 positives={}
 for name,t in teachers.items():positives[name]=t['positive'];positives[name+'-half']=.5*t['positive']
 readouts={m:score_values(x,q,a,positives,m) for m in recipe['readout_members']};err=float(np.max(np.abs(readouts[4]['native']-pfn)));assert err<1e-5
 tc4=predict(x,q,[case],{**profiles()['methods']['tabicl'],'members':4},'cuda')[0]
 pfn08=predict(x,q,[case],{**profiles()['methods']['tabpfn3'],'seed':20261108},'cuda')[0]
 v={'native-tc8':tc,'native-tc4':tc4,'native-pfn4':pfn,'native-pfn8':readouts[8]['native'],'native-pfn4-seed08':pfn08,'native-pair':.5*tc.astype(float)+.5*pfn.astype(float)}
 for name,t in teachers.items():
  v[name+'-teacher-query']=t['query']
  for m,rs in readouts.items():
   r=rs[name];prefix=name+'-r'+str(m)+'-';anchors={'tc8':tc,'tc4':tc4,'pfn4':readouts[4]['native'],'pfn8':readouts[8]['native'],'pfn4-seed08':pfn08,'teacher-query':t['query']}
   v.update({prefix+k:s for k,s in combine(r,anchors).items()});v[prefix+'half-V']=rs[name+'-half']
   same=rs['native'];aligned=quantile_match(r,same);v[prefix+'qmap-pfn']=.5*aligned+.5*same.astype(float)
   surrogate=quantile_match(r,tc);v[prefix+'tc-marginal-only']=.5*r.astype(float)+.5*surrogate
 assert all(s.shape==(len(q),) and np.isfinite(s).all() for s in v.values())
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'scores.npz',**v)
 np.savez_compressed(out/'teachers.npz',**{name+'-'+k:z for name,t in teachers.items() for k,z in t.items() if k!='c'})
 receipt={'task':task,'case':case,'config':recipe,'evaluation_read':False,'target_updates':0,'native_pfn_replay_max_difference':err,'c':{name:t['c'] for name,t in teachers.items()},'selected_fraction':{name:float((t['positive']>0).sum()/(len(x)-20)) for name,t in teachers.items()},'seconds':time.monotonic()-start}
 (out/'receipt.tmp').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8');(out/'receipt.tmp').replace(out/'receipt.json');print('CORE_SEALED',task['case'],round(receipt['seconds'],2),flush=True);gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--case',required=True);args=parser.parse_args();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cfg=json.loads((PROJECT/'configs/panel.json').read_text())
 for task in cfg['tasks']:
  if task['case']==args.case:run(task)
