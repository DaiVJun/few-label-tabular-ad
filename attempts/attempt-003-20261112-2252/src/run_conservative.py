"""New negative-vote mechanism on already observed development tasks only."""
import argparse,json,time,sys,gc
import numpy as np
import torch
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from teacher_support import load_features,load_cases
from src.baselines.run import load_scores
from pfn_mixed_values import score_mixed
from conservative_values import conditions
parser=argparse.ArgumentParser();parser.add_argument('--case',required=True);parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1);args=parser.parse_args()
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
cfg=json.loads((PROJECT/'configs/expanded-development-panel.json').read_text());recipe=json.loads((PROJECT/'configs/conservative-vote-batch.json').read_text())
for task in cfg['tasks']:
 if task['case']!=args.case:continue
 p,n=task['protocol'],task['dataset'];out=RUNS/'conservative-development'/p/n
 if (out/'receipt.json').exists():continue
 start=time.monotonic();x,q=load_features(p,n);case=load_cases(p,n)[0];a=np.array(case['known_a'])
 source=RUNS/('positive-reference' if task['seed']<=3 else 'confirmation')/p/n
 r=json.loads((source/'receipt.json').read_text());assert r['task']==task and r['case']==case
 with np.load(source/'teachers.npz',allow_pickle=False) as f:w=f['weight']
 osource=RUNS/'initial'/p/n if task['seed']<=3 else source
 r=json.loads((osource/'receipt.json').read_text());assert r['task']==task and r['case']==case
 with np.load(osource/'teachers.npz',allow_pickle=False) as f:o=f['outlier_mask']
 v=score_mixed(x,q,a,conditions(w,o,a));native=load_scores(p,n,'tabpfn3')[0];tc=load_scores(p,n,'tabicl')[0];err=float(np.max(np.abs(v['native']-native)));assert err<1e-5
 for name in list(v):v[name+'-plus-tc']=.5*tc.astype(float)+.5*v[name].astype(float)
 v['native-pair']=.5*tc.astype(float)+.5*native.astype(float)
 with np.load(source/'scores.npz',allow_pickle=False) as f:
  expected=f['reference-selective']
  prior_no=f['reference-selective-no-outlier'] if task['seed']>3 else None
 replay=float(np.max(np.abs(v['hard-outlier']-expected)));assert replay<1e-5
 if prior_no is not None:assert np.max(np.abs(v['no-outlier']-prior_no))<1e-5
 assert all(s.shape==(len(q),) and np.isfinite(s).all() for s in v.values())
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'scores.npz',**v)
 (out/'receipt.json').write_text(json.dumps({'task':task,'case':case,'config':recipe,'evaluation_read':False,'target_updates':0,'native_max_difference':err,'hard_outlier_replay_max_difference':replay,'seconds':time.monotonic()-start},indent=2)+'\n');print('CONSERVATIVE_SEALED',task['case'],round(time.monotonic()-start,2),flush=True)
