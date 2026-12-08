"""Development probe: continuous cross-fit marked-label probabilities at final PFN3 readout."""
import argparse,json,time,gc
import numpy as np
from scipy.stats import rankdata
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from dual_score import ROOT,ATTEMPT,load_features,load_cases,profiles
from src.baselines.run import predict,load_scores
from pfn_soft_values import score_values
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=range(4),required=True);args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/continuous-cf-vote-pilot.json").read_text())
for item in cfg["sources"][args.shard::4]:
 p,n=item["protocol"],item["dataset"];out=ROOT/"artifacts/runs"/ATTEMPT.name/"continuous-cf-vote/pilot"/p/n
 if (out/"receipt.json").exists():continue
 out.mkdir(parents=True,exist_ok=True);x,q=load_features(p,n);allcases=load_cases(p,n);indices=np.unique(np.linspace(0,len(allcases)-1,3,dtype=int));cases=[allcases[i] for i in indices]
 native=load_scores(p,n,"tabicl")[indices];values={};diag=[];teacher_values=[];start=time.monotonic()
 for ci,c in enumerate(cases):
  a=np.asarray(c["known_a"]);u=np.setdiff1d(np.arange(len(x)),a);folds=np.array_split(np.random.default_rng(20261108).permutation(u),2)
  raw=np.zeros(len(x));ranks=np.zeros(len(x))
  for k,held in enumerate(folds):
   support=np.concatenate([a,folds[1-k]]);case={"id":"same-given20a","known_a":list(range(20))}
   profile={**profiles()["methods"]["tabicl"],"members":2,"seed":20261107+k}
   raw[held]=predict(x[support],x[held],[case],profile,"cuda")[0]
   ranks[held]=(rankdata(raw[held],method="average")-.5)/len(held)
  conditions={"continuous":raw,"zero":np.zeros(len(x))}
  uniform=np.zeros(len(x));uniform[u]=raw[u].mean();conditions["uniform-continuous"]=uniform
  permuted=raw.copy();permuted[u]=np.random.default_rng(20261112).permutation(raw[u]);conditions["permuted-continuous"]=permuted
  ties=np.random.default_rng(20261108).permutation(len(u))
  order=u[np.lexsort((ties,-ranks[u]))]
  for fraction in [.1,.2,.3]:
   soft=np.zeros(len(x));soft[order[:int(len(u)*fraction)]]=.5;conditions["top"+str(int(100*fraction))+"-soft"]=soft
  random=np.zeros(len(x));random[np.random.default_rng(20261108).choice(u,size=len(u)//5,replace=False)]=.5;conditions["random20-soft"]=random
  current,dd=score_values(x,q,a,conditions)
  for name in list(current):
   if name not in ["native","zero"]:current[name+"-plus-tc"]=.5*native[ci].astype(float)+.5*current[name].astype(float)
  for name,v in current.items():values.setdefault(name,[]).append(v)
  diag.append({"case":c["id"],"zero_difference":float(np.abs(current["zero"]-current["native"]).max()),"U_marked_probability_mean":float(raw[u].mean()),"U_marked_probability_max":float(raw[u].max()),"decoder":dd})
  teacher_values.append(raw);gc.collect();torch.cuda.empty_cache();print("CONTINUOUS_CF_CASE",n,ci+1,len(cases),round(time.monotonic()-start,1),flush=True)
 np.savez_compressed(out/"scores.npz",**{k:np.stack(v) for k,v in values.items()})
 np.savez_compressed(out/"teacher.npz",probability=np.stack(teacher_values))
 (out/"receipt.json").write_text(json.dumps({"protocol":p,"dataset":n,"case_indices":indices.tolist(),"case_ids":[c["id"] for c in cases],"known_a":[c["known_a"] for c in cases],
  "config":cfg,"target_updates":0,"evaluation_read":False,"seconds":time.monotonic()-start,"diagnostics":diag},indent=2)+"\n")
 print("CONTINUOUS_CF_SEALED",n,flush=True)
