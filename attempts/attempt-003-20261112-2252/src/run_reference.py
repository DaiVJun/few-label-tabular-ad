"""Frozen first improvement batch; all labels used are this task's same20A."""
import argparse,json,time,sys,gc
import numpy as np
import torch
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from teacher_support import load_features,load_cases
from src.baselines.run import load_scores
from pfn_mixed_values import score_mixed
from positive_reference import crossfit_reference,vote_conditions
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True);parser.add_argument('--shards',type=int,default=2);parser.add_argument('--case');args=parser.parse_args()
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 config=json.loads((PROJECT/'configs/standard-panel.json').read_text());recipe=json.loads((PROJECT/'configs/positive-reference-batch.json').read_text())
 for task in config['tasks'][args.shard::args.shards]:
  if args.case and task['case']!=args.case:continue
  p,n=task['protocol'],task['dataset'];out=RUNS/'positive-reference'/p/n
  if (out/'receipt.json').exists():continue
  start=time.monotonic();x,q=load_features(p,n);case=load_cases(p,n)[0];known=np.asarray(case['known_a']);initial=RUNS/'initial'/p/n
  r=json.loads((initial/'receipt.json').read_text());assert r['task']==task and r['case']==case
  with np.load(initial/'teachers.npz',allow_pickle=False) as f:o=f['outlier_mask']
  raw,w,hard,c=crossfit_reference(x,known);conditions=vote_conditions(raw,w,hard,o,known)
  v=score_mixed(x,q,known,conditions);public=load_scores(p,n,'tabpfn3')[0];error=float(np.max(np.abs(v['native']-public)));assert error<1e-5
  tc=load_scores(p,n,'tabicl')[0]
  for name in list(v):v[name+'-plus-tc']=.5*tc.astype(float)+.5*v[name].astype(float)
  assert all(s.shape==(len(q),) and np.isfinite(s).all() for s in v.values())
  out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'scores.npz',**v);np.savez_compressed(out/'teachers.npz',raw=raw,weight=w,hard=hard)
  receipt={'task':task,'case':case,'config':recipe,'evaluation_read':False,'target_updates':0,'c':c,'U_weight_mean':float(w.sum()/(len(x)-20)),'native_max_difference':error,'seconds':time.monotonic()-start}
  (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('REFERENCE_SEALED',p,n,'c',round(c,5),'mean_weight',round(receipt['U_weight_mean'],5),'seconds',round(receipt['seconds'],2),flush=True)
  gc.collect();torch.cuda.empty_cache()
