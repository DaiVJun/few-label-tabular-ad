"""Extra-view and teacher-query controls: distinguish U-vote information from extra ensemble calls."""
import argparse,json,time,sys,gc
import numpy as np
import torch
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from teacher_support import load_features,load_cases,profiles
from src.baselines.run import predict,load_scores
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True);parser.add_argument('--shards',type=int,default=2);parser.add_argument('--case');args=parser.parse_args()
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 config=json.loads((PROJECT/'configs/standard-panel.json').read_text());recipe=json.loads((PROJECT/'configs/fusion-controls.json').read_text())
 for task in config['tasks'][args.shard::args.shards]:
  if args.case and task['case']!=args.case:continue
  p,n=task['protocol'],task['dataset'];out=RUNS/'fusion-controls'/p/n
  if (out/'receipt.json').exists():continue
  start=time.monotonic();x,q=load_features(p,n);case=load_cases(p,n)[0];known=np.asarray(case['known_a']);u=np.setdiff1d(np.arange(len(x)),known)
  tc,pfn=[load_scores(p,n,m)[0] for m in ['tabicl','tabpfn3']]
  p8=predict(x,q,[case],{**profiles()['methods']['tabpfn3'],'members':8},'cuda')[0]
  t12=predict(x,q,[case],{**profiles()['methods']['tabicl'],'members':12},'cuda')[0]
  folds=np.array_split(np.random.default_rng(20261108).permutation(u),2);teacher=[];replay=0.
  initial=RUNS/'initial'/p/n;r=json.loads((initial/'receipt.json').read_text());assert r['task']==task and r['case']==case
  with np.load(initial/'teachers.npz',allow_pickle=False) as f:old=f['conditional']
  for k,held in enumerate(folds):
   support=np.r_[known,folds[1-k]];profile={**profiles()['methods']['tabicl'],'members':2,'seed':20261107+k}
   z=predict(x[support],np.r_[x[held],q],[{'id':'same20A','known_a':list(range(20))}],profile,'cuda')[0]
   replay=max(replay,float(np.max(np.abs(z[:len(held)]-old[held]))));teacher.append(z[len(held):])
  assert replay<1e-5
  tq=np.mean(teacher,axis=0);v={'pfn8':p8,'tc12':t12,'teacher-query':tq,'pair-tc8-pfn8':.5*tc.astype(float)+.5*p8.astype(float),'pair-tc12-pfn4':.5*t12.astype(float)+.5*pfn.astype(float),'support-ensemble':.25*tc.astype(float)+.25*tq.astype(float)+.5*pfn.astype(float),'teacher-query-pfn-pair':.5*tq.astype(float)+.5*pfn.astype(float)}
  assert all(s.shape==(len(q),) and np.isfinite(s).all() for s in v.values())
  out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'scores.npz',**v)
  (out/'receipt.json').write_text(json.dumps({'task':task,'case':case,'config':recipe,'evaluation_read':False,'target_updates':0,'teacher_replay_max_difference':replay,'seconds':time.monotonic()-start},indent=2)+'\n')
  print('FUSION_CONTROL_SEALED',p,n,round(time.monotonic()-start,2),flush=True);gc.collect();torch.cuda.empty_cache()
