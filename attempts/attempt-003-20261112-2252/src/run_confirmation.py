"""Frozen selected method and declared controls on repeat seeds; scorer forbids hidden truth."""
import argparse,json,time,sys,gc
import numpy as np
import torch
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from teacher_support import load_features,load_cases,profiles
from src.baselines.run import load_scores,predict
from reference_detector import prepare
from vote_selection import conditional_scores,vote_masks,readout_values
from pfn_mixed_values import score_mixed

def teacher_query(x,q,a,old):
 u=np.setdiff1d(np.arange(len(x)),a);rng=np.random.default_rng(20261108);af=np.array_split(rng.permutation(a),2);uf=np.array_split(rng.permutation(u),2);scores=[];err=0.
 for k in range(2):
  support=np.r_[af[1-k],uf[1-k]];held=np.r_[af[k],uf[k]]
  z=predict(x[support],np.r_[x[held],q],[{'id':'same20A-held-positive','known_a':list(range(10))}],{**profiles()['methods']['tabicl'],'members':2,'seed':20261107+k},'cuda')[0]
  err=max(err,float(np.max(np.abs(z[:len(held)]-old[held]))));scores.append(z[len(held):])
 assert err<1e-5
 return np.mean(scores,axis=0),err

def run(task,recipe,folder='confirmation'):
 p,n=task['protocol'],task['dataset'];out=RUNS/folder/p/n
 if (out/'receipt.json').exists():return
 start=time.monotonic();x,q=load_features(p,n);case=load_cases(p,n)[0];a=np.array(case['known_a']);u=np.setdiff1d(np.arange(len(x)),a)
 selected,d=prepare(x,a);raw=conditional_scores(x,a);c,o=vote_masks(x,a,raw,d['outlier'],d['outlier_fold']);original=readout_values(c,o)
 raw_soft=d['raw'].copy();raw_soft[a]=0;perm=np.arange(len(x));perm[u]=np.random.default_rng(20261112).permutation(u)
 conditions={'reference-selective':selected,'original':original,'reference-selective-no-outlier':(selected[0],1-selected[0]),'joint-raw-soft':(raw_soft,1-raw_soft),'selected-values-permuted':(selected[0][perm],selected[1][perm])}
 if recipe.get('is_conservative_confirmation',False):
  from conservative_values import conditions as conservative_conditions
  conservative=conservative_conditions(d['weight'],o,a);conditions.update(conservative)
  for name in ['no-outlier','conditional-outlier']:
   positive,negative=conservative[name];conditions[name+'-permuted']=(positive[perm],negative[perm])
 v=score_mixed(x,q,a,conditions);native=load_scores(p,n,'tabpfn3')[0];tc=load_scores(p,n,'tabicl')[0];err=float(np.max(np.abs(v['native']-native)));assert err<1e-5
 for name in list(v):v[name+'-plus-tc']=.5*tc.astype(float)+.5*v[name].astype(float)
 v['native-pair']=.5*tc.astype(float)+.5*native.astype(float)
 method_seconds=time.monotonic()-start
 p8=predict(x,q,[case],{**profiles()['methods']['tabpfn3'],'members':8},'cuda')[0];t12=predict(x,q,[case],{**profiles()['methods']['tabicl'],'members':12},'cuda')[0]
 tq,replay=teacher_query(x,q,a,d['raw']);v.update({'pair-tc8-pfn8':.5*tc.astype(float)+.5*p8.astype(float),'pair-tc12-pfn4':.5*t12.astype(float)+.5*native.astype(float),'pair-tc12-pfn8':.5*t12.astype(float)+.5*p8.astype(float),'joint-tc-support-ensemble':.25*tc.astype(float)+.25*tq.astype(float)+.5*native.astype(float)})
 assert all(s.shape==(len(q),) and np.isfinite(s).all() for s in v.values())
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'scores.npz',**v);np.savez_compressed(out/'teachers.npz',**{k:z for k,z in d.items() if k!='c'})
 receipt={'task':task,'case':case,'config':recipe,'evaluation_read':False,'target_updates':0,'native_max_difference':err,'teacher_replay_max_difference':replay,'c':d['c'],'selected_U_fraction':float((d['weight'][u]>=.5).mean()),'U_weight_mean':float(d['weight'][u].mean()),'method_and_original_ablations_seconds':method_seconds,'all_controls_seconds':time.monotonic()-start}
 (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('CONFIRMATION_SEALED',task['case'],round(receipt['all_controls_seconds'],2),flush=True);gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--case',required=True);parser.add_argument('--panel',default='configs/repeat-panel.json');parser.add_argument('--selection',default='configs/selected-reference.json');parser.add_argument('--folder',default='confirmation');args=parser.parse_args()
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cfg=json.loads((PROJECT/args.panel).read_text());recipe=json.loads((PROJECT/args.selection).read_text())
 for task in cfg['tasks']:
  if task['case']==args.case:run(task,recipe,args.folder)
