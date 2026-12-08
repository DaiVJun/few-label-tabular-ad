"""Frozen standard-panel baselines and a paired factorial test of U voting versus model fusion."""
import argparse,json,time,gc,sys
from pathlib import Path
import numpy as np
import torch
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from teacher_support import load_features,load_cases,teacher_scores
from src.baselines.run import run_dataset,load_scores
from vote_selection import conditional_scores,vote_masks,readout_values
from pfn_mixed_values import score_mixed

def run_one(task,kind):
 p,n=task['protocol'],task['dataset'];start=time.monotonic()
 gpu=['tabicl','tabicl-16','tabpfn3','iclad-port-20a','tactic-noisy']
 cpu=['deep-sad','rosas','extra-trees','lightgbm','isolation-forest','lof']
 if kind in ['gpu','cpu']:
  run_dataset(p,n,gpu if kind=='gpu' else cpu);print('BASELINES_DONE',p,n,kind,round(time.monotonic()-start,2),flush=True);return
 out=RUNS/'initial'/p/n
 if (out/'receipt.json').exists():return
 x,q=load_features(p,n);cases=load_cases(p,n);assert len(cases)==1
 native=load_scores(p,n,'tabicl')[0];public_pfn=load_scores(p,n,'tabpfn3')[0]
 a=np.asarray(cases[0]['known_a']);u=np.setdiff1d(np.arange(len(x)),a)
 t,fold=teacher_scores(x);raw=conditional_scores(x,a);c,o=vote_masks(x,a,raw,t,fold);only=o&~c
 positive,negative=readout_values(c,o)
 rng=np.random.default_rng(20261112);rand=np.zeros(len(x),dtype=bool);rand[rng.choice(u[~only[u]],int(c.sum()),replace=False)]=True
 pp=np.zeros(len(x));nn=np.ones(len(x));pp[u]=c.sum()/len(u);nn[u]=(len(u)-c.sum()-only.sum())/len(u)
 conditions={'original':(positive,negative),'conditional-only':(c.astype(float),1-c.astype(float)),
  'outlier-only':(np.zeros(len(x)),1-o.astype(float)),
  'matched-random-positive':(rand.astype(float),1-rand.astype(float)-only),'uniform-total-values':(pp,nn)}
 v=score_mixed(x,q,a,conditions);error=float(np.max(np.abs(v['native']-public_pfn)));assert error<1e-5,(p,n,error)
 for name in list(v):v[name+'-plus-tc']=.5*native.astype(float)+.5*v[name].astype(float)
 v['tabicl']=native;v['native-pair']=.5*native.astype(float)+.5*public_pfn.astype(float)
 assert all(s.shape==(len(q),) and np.isfinite(s).all() for s in v.values())
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'scores.npz',**v)
 np.savez_compressed(out/'teachers.npz',conditional=raw,outlier=t,outlier_fold=fold,conditional_mask=c,outlier_mask=o)
 receipt={'task':task,'case':cases[0],'config':json.loads((PROJECT/'configs/initial-experiments.json').read_text()),'target_updates':0,'evaluation_read':False,'native_pfn_max_difference':error,'seconds':time.monotonic()-start,'conditional_rows':int(c.sum()),'outlier_only_rows':int(only.sum())}
 (out/'receipt.tmp').write_text(json.dumps(receipt,indent=2)+'\n');(out/'receipt.tmp').replace(out/'receipt.json')
 gc.collect();torch.cuda.empty_cache();print('INITIAL_SEALED',p,n,round(receipt['seconds'],2),flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--kind',choices=['gpu','cpu','initial'],required=True);parser.add_argument('--shard',type=int,required=True);parser.add_argument('--shards',type=int,default=2);parser.add_argument('--panel',default='configs/standard-panel.json');parser.add_argument('--dataset');parser.add_argument('--case');args=parser.parse_args()
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 config=json.loads((PROJECT/args.panel).read_text())
 for task in config['tasks'][args.shard::args.shards]:
  if args.case and task['case']!=args.case:continue
  if args.dataset and task['dataset']!=args.dataset:continue
  run_one(task,args.kind)
