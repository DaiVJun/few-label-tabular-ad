"""Teacher agreement and same20A competence gating. No hidden truth is accessible."""
import argparse,json,time,sys,gc
import numpy as np
import torch
from scipy.stats import rankdata
from project_paths import ROOT,PROJECT,RUNS
sys.path.insert(0,str(ROOT))
from teacher_support import load_features,load_cases,profiles
from src.baselines.run import predict,load_scores
from pfn_mixed_values import score_mixed

def joint_teacher(x,a,q,method):
 u=np.setdiff1d(np.arange(len(x)),a);rng=np.random.default_rng(20261108);af=np.array_split(rng.permutation(a),2);uf=np.array_split(rng.permutation(u),2)
 raw=np.zeros(len(x));ranks=np.zeros(len(x));queries=[]
 for k in range(2):
  support=np.r_[af[1-k],uf[1-k]];held=np.r_[af[k],uf[k]]
  profile={**profiles()['methods'][method],'members':2,'seed':20261107+k}
  z=predict(x[support],np.r_[x[held],q],[{'id':'same20A-held-positive','known_a':list(range(len(af[1-k])))}],profile,'cuda')[0];raw[held]=z[:len(held)];queries.append(z[len(held):])
  ranks[uf[k]]=(rankdata(raw[uf[k]],method='average')-.5)/len(uf[k])
 c=float(np.clip(raw[a].mean(),1e-6,1-1e-6));g=np.clip(raw,0,1-1e-6);w=np.clip((1-c)/c*g/(1-g),0,1);w[a]=0
 ties=np.random.default_rng(20261108).permutation(len(u));selected=u[np.lexsort((ties,-ranks[u]))[:len(u)//5]]
 return raw,w,np.isin(np.arange(len(x)),selected),c,af,uf,np.mean(queries,axis=0)

def competence_gate(tc,pfn,af,uf):
 values=[]
 for ap,up in zip(af,uf):
  v=[]
  for s in [tc,pfn]:
   bg=np.sort(s[up]);v.append((np.searchsorted(bg,s[ap],side='left')+np.searchsorted(bg,s[ap],side='right'))/(2*len(bg)))
  values.extend(np.stack(v,axis=1).tolist())
 values=np.asarray(values);diff=values[:,0]-values[:,1];rng=np.random.default_rng(20261112);boot=diff[rng.integers(20,size=(2000,20))].mean(1)
 wt=float(np.mean(boot>0)+.5*np.mean(boot==0));return wt,values

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True);parser.add_argument('--shards',type=int,default=2);parser.add_argument('--case');args=parser.parse_args()
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cfg=json.loads((PROJECT/'configs/standard-panel.json').read_text());recipe=json.loads((PROJECT/'configs/cross-teacher-batch.json').read_text())
 for task in cfg['tasks'][args.shard::args.shards]:
  if args.case and task['case']!=args.case:continue
  p,n=task['protocol'],task['dataset'];out=RUNS/'cross-teacher'/p/n
  if (out/'receipt.json').exists():continue
  start=time.monotonic();x,q=load_features(p,n);case=load_cases(p,n)[0];a=np.asarray(case['known_a']);u=np.setdiff1d(np.arange(len(x)),a)
  prior=RUNS/'positive-reference'/p/n;initial=RUNS/'initial'/p/n
  for folder in [prior,initial]:
   r=json.loads((folder/'receipt.json').read_text());assert r['task']==task and r['case']==case
  with np.load(prior/'teachers.npz',allow_pickle=False) as f:tr,tw,th=f['raw'],f['weight'],f['hard']
  with np.load(initial/'teachers.npz',allow_pickle=False) as f:o=f['outlier_mask']
  pr,pw,ph,c,af,uf,pq=joint_teacher(x,a,q,'tabpfn3');replay,_,_,_,_,_,tq=joint_teacher(x,a,q,'tabicl');teacher_error=float(np.max(np.abs(replay-tr)));assert teacher_error<1e-5;wt,concordance=competence_gate(tr,pr,af,uf);rho=max(0,2*wt-1)
  shuffled=pw.copy();shuffled[u]=np.random.default_rng(20261112).permutation(pw[u])
  both=th&ph;union=th|ph|o
  conditions={'pfn-reference-soft':(pw,1-pw),'consensus-product':(tw*pw,(1-tw)*(1-pw)),
   'consensus-product-shuffled':(tw*shuffled,(1-tw)*(1-shuffled)),
   'pfn-hard20':(ph.astype(float),1-ph.astype(float)-(o&~ph)),
   'consensus-hard20':(both.astype(float),1-both.astype(float)-(union&~both)),
   'pfn-abstain20':(np.zeros(len(x)),1-ph.astype(float))}
  v=score_mixed(x,q,a,conditions);native=load_scores(p,n,'tabpfn3')[0];tc=load_scores(p,n,'tabicl')[0]
  err=float(np.max(np.abs(v['native']-native)));assert err<1e-5
  for name in list(v):v[name+'-plus-tc']=.5*tc.astype(float)+.5*v[name].astype(float)
  with np.load(initial/'scores.npz',allow_pickle=False) as f:original=f['original']
  with np.load(prior/'scores.npz',allow_pickle=False) as f:reference=f['reference-soft']
  control=RUNS/'fusion-controls'/p/n;r=json.loads((control/'receipt.json').read_text());assert r['task']==task and r['case']==case
  with np.load(control/'scores.npz',allow_pickle=False) as f:t12,p8=f['tc12'],f['pfn8']
  v['pair-tc12-pfn8']=.5*t12.astype(float)+.5*p8.astype(float)
  v['joint-teacher-pair']=.5*tq.astype(float)+.5*pq.astype(float)
  v['joint-support-ensemble']=.25*(tc.astype(float)+tq.astype(float)+native.astype(float)+pq.astype(float))
  v['auc-gated-native-pair']=wt*tc.astype(float)+(1-wt)*native.astype(float)
  for name,s in [('original',original),('reference',reference),('consensus',v['consensus-product'])]:
   v['auc-gated-'+name]=.5*tc.astype(float)+.5*((1-rho)*native.astype(float)+rho*s.astype(float))
  assert all(s.shape==(len(q),) and np.isfinite(s).all() for s in v.values())
  out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'scores.npz',**v);np.savez_compressed(out/'teachers.npz',raw=pr,weight=pw,hard=ph,concordance=concordance,tc_query=tq,pfn_query=pq)
  (out/'receipt.json').write_text(json.dumps({'task':task,'case':case,'config':recipe,'evaluation_read':False,'target_updates':0,'c_pfn':c,'gate_TC_weight':wt,'rho':rho,'PU_AUC_TC':float(concordance[:,0].mean()),'PU_AUC_PFN':float(concordance[:,1].mean()),'native_max_difference':err,'TC_teacher_replay_max_difference':teacher_error,'seconds':time.monotonic()-start},indent=2)+'\n')
  print('CROSS_TEACHER_SEALED',task['case'],'wTC',round(wt,4),'rho',round(rho,4),round(time.monotonic()-start,2),flush=True);gc.collect();torch.cuda.empty_cache()
