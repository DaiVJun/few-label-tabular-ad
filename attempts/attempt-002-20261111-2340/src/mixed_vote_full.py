"""FullA development, same current20A CF teacher and final vote semantics; frozen sourceinputs untouched."""
import argparse,json,time,gc
import numpy as np
from scipy.stats import rankdata
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from dual_score import ROOT,ATTEMPT,load_features,load_cases,masks,profiles
from src.baselines.run import load_scores,predict
from pfn_mixed_values import score_mixed
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=range(4),required=True);args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/mixed-vote-full-development.json").read_text())
for item in cfg["sources"][args.shard::4]:
 p,n=item["protocol"],item["dataset"];out=ROOT/"artifacts/runs"/ATTEMPT.name/"mixed-vote/development"/p/n
 if (out/"receipt.json").exists():continue
 previous=ROOT/"artifacts/runs"/ATTEMPT.name/"continuous-cf-vote/pilot"/p/n
 r=json.loads((previous/"receipt.json").read_text());cases=load_cases(p,n)
 assert r["case_ids"]==[cases[i]["id"] for i in r["case_indices"]] and r["known_a"]==[cases[i]["known_a"] for i in r["case_indices"]]
 with np.load(previous/"teacher.npz",allow_pickle=False) as f:prior_probability=f["probability"]
 lookup={i:prior_probability[k] for k,i in enumerate(r["case_indices"])}
 old=ROOT/"artifacts/runs"/ATTEMPT.name/"pfn-vote"/("confirmation" if p=="vote-confirmation-v1" else "development")/p/n
 with np.load(old/("teacher08.npz" if p=="vote-confirmation-v1" else "teacher.npz"),allow_pickle=False) as f:t,fold=f["score"],f["fold"]
 x,q=load_features(p,n);native=load_scores(p,n,"tabicl");out.mkdir(parents=True,exist_ok=True);values={};stats=[];teacher_values=[];start=time.monotonic()
 for ci,c in enumerate(cases):
  a=np.asarray(c["known_a"]);u=np.setdiff1d(np.arange(len(x)),a);folds=np.array_split(np.random.default_rng(20261108).permutation(u),2)
  raw=lookup[ci].copy() if ci in lookup else np.zeros(len(x));ranks=np.zeros(len(x));tacr=np.zeros(len(x))
  for k,held in enumerate(folds):
   if ci not in lookup:
    support=np.concatenate([a,folds[1-k]]);profile={**profiles()["methods"]["tabicl"],"members":2,"seed":20261107+k}
    raw[held]=predict(x[support],x[held],[{"id":"same-given20a","known_a":list(range(20))}],profile,"cuda")[0]
   ranks[held]=(rankdata(raw[held],method="average")-.5)/len(held)
  assert not raw[a].any() and np.isfinite(raw).all()
  for k in range(2):
   ids=u[fold[u]==k];tacr[ids]=(rankdata(t[ids],method="average")-.5)/len(ids)
  ties=np.random.default_rng(20261108).permutation(len(u));tc=np.zeros(len(x),dtype=bool);tc[u[np.lexsort((ties,-ranks[u]))[:len(u)//5]]]=True
  mix=np.zeros(len(x),dtype=bool);mix[u[np.lexsort((ties,-.5*(ranks[u]+tacr[u])))[:len(u)//5]]]=True
  tac=masks(a,t,fold)["selected"];only=tac&~tc
  zero=np.zeros(len(x));one=np.ones(len(x));half=.5*tc
  rnd=np.zeros(len(x),dtype=bool);eligible=u[~tc[u]];rnd[np.random.default_rng(20261112).choice(eligible,size=int(only.sum()),replace=False)]=True
  conditions={"zero":(zero,one),"tc-soft":(half,1-half),"tc-positive":(tc.astype(float),1-tc.astype(float)),
   "tc-abstain":(zero,1-tc.astype(float)),"tactic-abstain":(zero,1-tac.astype(float)),
   "tc-soft-tactic-abstain":(half,1-half-only),"tc-positive-tactic-abstain":(tc.astype(float),1-tc.astype(float)-only),
   "tc-positive-random-abstain":(tc.astype(float),1-tc.astype(float)-rnd),"tc-tactic-rank-soft":(.5*mix,1-.5*mix)}
  current=score_mixed(x,q,a,conditions)
  for name in list(current):
   if name not in ["native","zero"]:current[name+"-plus-tc"]=.5*native[ci].astype(float)+.5*current[name].astype(float)
  for name,v in current.items():values.setdefault(name,[]).append(v)
  stats.append({"case":c["id"],"tc_H":int(tc.sum()),"tactic_only_H":int(only.sum()),"zero_max_difference":float(np.abs(current["zero"]-current["native"]).max()),"teacher_reused":ci in lookup})
  teacher_values.append(raw);gc.collect();torch.cuda.empty_cache();print("MIXED_FULL_CASE",n,ci+1,len(cases),round(time.monotonic()-start,1),flush=True)
 np.savez_compressed(out/"scores.npz",**{k:np.stack(v) for k,v in values.items()})
 np.savez_compressed(out/"teacher.npz",probability=np.stack(teacher_values))
 (out/"receipt.json").write_text(json.dumps({"protocol":p,"dataset":n,"case_indices":list(range(len(cases))),"case_ids":[c["id"] for c in cases],"known_a":[c["known_a"] for c in cases],
  "config":cfg,"target_updates":0,"evaluation_read":False,"seconds":time.monotonic()-start,"diagnostics":stats},indent=2)+"\n")
 print("MIXED_FULL_SEALED",n,flush=True)
