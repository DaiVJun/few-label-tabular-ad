"""Frozen primary and predeclared controls; every scorer is denied evaluation truth."""
import argparse,json,time,gc
import numpy as np
from scipy.stats import rankdata
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from dual_score import ROOT,ATTEMPT,load_features,load_cases,profiles,teacher_scores,masks,run_dataset
from src.baselines.run import predict,load_scores
from vote_selection import conditional_scores,vote_masks,readout_values
from pfn_mixed_values import score_mixed
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=range(4),required=True);args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/dual-vote-confirmation.json").read_text());recipe=json.loads((ATTEMPT/cfg["recipe"]).read_text());p=cfg["protocol"]
assert recipe["readout"]["promotion"]==1 and recipe["fusion"]["weights"]==[.5,.5]
def chosen(known,raw,fold_seed,fraction=.2):
 u=np.setdiff1d(np.arange(len(raw)),known);rank=np.zeros(len(raw))
 for held in np.array_split(np.random.default_rng(fold_seed).permutation(u),2):rank[held]=(rankdata(raw[held],method="average")-.5)/len(held)
 ties=np.random.default_rng(20261108).permutation(len(u));h=np.zeros(len(raw),dtype=bool);h[u[np.lexsort((ties,-rank[u]))[:int(len(u)*fraction)]]]=True
 return h,rank
for n in cfg["gpu_workers"][args.shard]:
 out=ROOT/"artifacts/runs"/ATTEMPT.name/"dual-vote/confirmation"/p/n
 if (out/"receipt.json").exists():continue
 start=time.monotonic()
 run_dataset(p,n,["tabicl","tabicl-16","tabpfn3","iclad-port-20a","tactic-noisy"],cache_only=False)
 out.mkdir(parents=True,exist_ok=True);x,q=load_features(p,n);cases=load_cases(p,n);native=load_scores(p,n,"tabicl")
 t0,f0=teacher_scores(x,out/"teacher08.npz",20261108);t9,f9=teacher_scores(x,out/"teacher09.npz",20261109)
 values={};stats=[];teachers=[];selected_masks=[]
 for ci,c in enumerate(cases):
  a=np.asarray(c["known_a"]);u=np.setdiff1d(np.arange(len(x)),a)
  raw=conditional_scores(x,a);tc,tac=vote_masks(x,a,raw,t0,f0);only=tac&~tc;positive,negative=readout_values(tc,tac)
  zero=np.zeros(len(x));one=np.ones(len(x));_,crank=chosen(a,raw,20261108)
  trank=np.zeros(len(x))
  for k in range(2):
   ids=u[f0[u]==k];trank[ids]=(rankdata(t0[ids],method="average")-.5)/len(ids)
  ties=np.random.default_rng(20261108).permutation(len(u));mix=np.zeros(len(x),dtype=bool);mix[u[np.lexsort((ties,-.5*(crank[u]+trank[u])))[:len(u)//5]]]=True
  rng=np.random.default_rng(20261112);random_p=np.zeros(len(x),dtype=bool);random_p[rng.choice(u,len(u)//5,replace=False)]=True
  eligible=u[~tc[u]];random_e=np.zeros(len(x),dtype=bool);random_e[rng.choice(eligible,int(only.sum()),replace=False)]=True
  uniform=1-tc.astype(float);uniform[eligible]*=1-float(only.sum()/len(eligible))
  conditions={"primary-readout":(positive,negative),"zero":(zero,one),"tc-only":(tc.astype(float),1-tc.astype(float)),
   "tactic-only":(zero,1-tac.astype(float)),"conditional-abstain":(zero,1-(tc|tac).astype(float)),
   "soft-positive":(.5*tc,1-.5*tc-only),"swapped-roles":(tac.astype(float),1-tac.astype(float)-(tc&~tac)),
   "rank-average-soft":(.5*mix,1-.5*mix),"random-promotion":readout_values(random_p,tac),
   "random-abstention":(positive,1-positive-random_e),"uniform-abstention":(positive,uniform)}
  for fraction in [.1,.3]:
   h,_=chosen(a,raw,20261108,fraction);conditions["conditional"+str(int(100*fraction))]=readout_values(h,tac)
   h=masks(a,t0,f0,fraction)["selected"];conditions["outlier"+str(int(100*fraction))]=readout_values(tc,h)
  raw9=conditional_scores(x,a,fold_seed=20261109);c9,o9=vote_masks(x,a,raw9,t9,f9,20261109)
  conditions["teacherfold09"]=readout_values(c9,o9)
  resub=np.zeros(len(x));groups=np.array_split(np.random.default_rng(20261108).permutation(u),2)
  for k,held in enumerate(groups):
   support=np.r_[a,groups[1-k],held];profile={**profiles()["methods"]["tabicl"],"members":2,"seed":20261107+k}
   resub[held]=predict(x[support],x[held],[{"id":"same-given20a","known_a":list(range(20))}],profile,"cuda")[0]
  hr,_=chosen(a,resub,20261108);conditions["resubstitution"]=readout_values(hr,tac)
  current=score_mixed(x,q,a,conditions,upstream_condition=(positive,negative))
  for name in list(current):
   if name not in ["native","zero"]:current[name+"-plus-tc"]=.5*native[ci].astype(float)+.5*current[name].astype(float)
  current["primary"]=current["primary-readout-plus-tc"]
  profile={**profiles()["methods"]["tabpfn3"],"members":8}
  current["pfn8"]=predict(x,q,[c],profile,"cuda")[0]
  current["native-pair16views"]=.5*native[ci].astype(float)+.5*current["pfn8"].astype(float)
  raw8=conditional_scores(x,a,backbone_seed=20261108);c8,o8=vote_masks(x,a,raw8,t0,f0);v8=score_mixed(x,q,a,{"primary":readout_values(c8,o8)},seed=20261108)
  tc8=predict(x,q,[c],{**profiles()["methods"]["tabicl"],"seed":20261108},"cuda")[0]
  current["tc-seed08"]=tc8;current["pfn-seed08"]=v8["native"]
  current["native-pair-seed08"]=.5*tc8.astype(float)+.5*v8["native"].astype(float)
  current["primary-seed08"]=.5*tc8.astype(float)+.5*v8["primary"].astype(float)
  for name,v in current.items():values.setdefault(name,[]).append(v)
  stats.append({"case":c["id"],"conditional_rows":int(tc.sum()),"outlier_only_rows":int(only.sum()),"zero_max_difference":float(np.abs(current["zero"]-current["native"]).max())})
  teachers.append({"conditional07":raw,"conditional08":raw8,"conditional_fold09":raw9,"conditional_resubstitution":resub})
  selected_masks.append({"conditional":tc,"outlier":tac,"random-promotion":random_p,"random-extra":random_e,"resubstitution":hr})
  gc.collect();torch.cuda.empty_cache();print("DUAL_VOTE_CASE",n,ci+1,len(cases),round(time.monotonic()-start,1),flush=True)
 np.savez_compressed(out/"scores.npz",**{k:np.stack(v) for k,v in values.items()})
 np.savez_compressed(out/"conditional-teachers.npz",**{k:np.stack([v[k] for v in teachers]) for k in teachers[0]})
 np.savez_compressed(out/"masks.npz",**{k:np.stack([v[k] for v in selected_masks]).astype(np.uint8) for k in selected_masks[0]})
 (out/"receipt.json").write_text(json.dumps({"protocol":p,"dataset":n,"case_ids":[c["id"] for c in cases],"known_a":[c["known_a"] for c in cases],
  "recipe":recipe,"target_parameter_updates":0,"target_given_labels":20,"confirmed_normal_labels":0,"evaluation_read":False,"seconds":time.monotonic()-start,"diagnostics":stats},indent=2)+"\n")
 print("DUAL_VOTE_SEALED",n,flush=True)
