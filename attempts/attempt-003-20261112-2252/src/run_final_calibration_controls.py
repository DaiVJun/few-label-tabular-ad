"""Same-total uniform U vote and generic score-scale controls; no truth access."""
import argparse,json,sys,time
import numpy as np
import torch
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from teacher_support import load_features,load_cases
from src.baselines.run import load_scores
from pfn_mixed_values import score_mixed
parser=argparse.ArgumentParser();parser.add_argument('--case',required=True);args=parser.parse_args()
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
cfg=json.loads((PROJECT/'configs/final-repeat-panel.json').read_text());recipe=json.loads((PROJECT/'configs/final-calibration-controls.json').read_text());selection=json.loads((PROJECT/'configs/final-selected-reference.json').read_text());assert selection['vote_mode']=='no-outlier'
for task in cfg['tasks']:
 if task['case']!=args.case:continue
 p,n=task['protocol'],task['dataset'];out=RUNS/'final-calibration-controls'/p/n
 if (out/'receipt.json').exists():continue
 start=time.monotonic();x,q=load_features(p,n);case=load_cases(p,n)[0];a=np.array(case['known_a']);u=np.setdiff1d(np.arange(len(x)),a);source=RUNS/'final-confirmation'/p/n
 receipt=json.loads((source/'receipt.json').read_text());assert receipt['task']==task and receipt['case']==case and receipt['config']==selection
 with np.load(source/'teachers.npz',allow_pickle=False) as f:w=f['weight']
 positive=w*(w>=.5);r=float(positive[u].mean());pp=np.zeros(len(x));nn=np.ones(len(x));pp[u]=r;nn[u]=1-r
 assert np.isclose(pp[u].sum(),positive[u].sum()) and np.isclose(nn[u].sum(),(1-positive[u]).sum())
 v=score_mixed(x,q,a,{'uniform-values':(pp,nn)});native=load_scores(p,n,'tabpfn3')[0];tc=load_scores(p,n,'tabicl')[0];err=float(np.max(np.abs(v['native']-native)));assert err<1e-5
 v={'matched-uniform-values':v['uniform-values'],'mass-shift-native':r+(1-r)*native.astype(float)}
 for name in list(v):v[name+'-plus-tc']=.5*tc.astype(float)+.5*v[name].astype(float)
 assert all(s.shape==(len(q),) and np.isfinite(s).all() for s in v.values())
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'scores.npz',**v)
 (out/'receipt.json').write_text(json.dumps({'task':task,'case':case,'config':recipe,'evaluation_read':False,'r':r,'native_max_difference':err,'seconds':time.monotonic()-start,'target_updates':0},indent=2)+'\n');print('CALIBRATION_CONTROL_SEALED',task['case'],round(time.monotonic()-start,2),flush=True)
