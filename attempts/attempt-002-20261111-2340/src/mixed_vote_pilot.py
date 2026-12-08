"""Development: conditional promotion versus unconditional abstention, with same20A and frozen relations."""
import argparse,json,time,gc
import numpy as np
from scipy.stats import rankdata
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from dual_score import ROOT,ATTEMPT,load_features,load_cases,masks
from src.baselines.run import load_scores
from pfn_mixed_values import score_mixed
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=range(4),required=True);args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/mixed-vote-pilot.json").read_text())
for item in cfg["sources"][args.shard::4]:
 p,n=item["protocol"],item["dataset"];out=ROOT/"artifacts/runs"/ATTEMPT.name/"mixed-vote/pilot"/p/n
 if (out/"receipt.json").exists():continue
 previous=ROOT/"artifacts/runs"/ATTEMPT.name/"continuous-cf-vote/pilot"/p/n
 r=json.loads((previous/"receipt.json").read_text());indices=np.array(r["case_indices"]);allcases=load_cases(p,n);cases=[allcases[i] for i in indices]
 assert r["case_ids"]==[c["id"] for c in cases] and r["known_a"]==[c["known_a"] for c in cases]
 with np.load(previous/"teacher.npz",allow_pickle=False) as f:probability=f["probability"]
 prior=ROOT/"artifacts/runs"/ATTEMPT.name/"native-cf-vote/pilot"/p/n
 with np.load(prior/"risks.npz",allow_pickle=False) as f:tcmask=f["tc"].astype(bool);mixmask=f["tc-tactic"].astype(bool)
 old=ROOT/"artifacts/runs"/ATTEMPT.name/"pfn-vote"/("confirmation" if p=="vote-confirmation-v1" else "development")/p/n
 with np.load(old/("teacher08.npz" if p=="vote-confirmation-v1" else "teacher.npz"),allow_pickle=False) as f:t,fold=f["score"],f["fold"]
 x,q=load_features(p,n);native=load_scores(p,n,"tabicl")[indices];out.mkdir(parents=True,exist_ok=True);values={};stats=[];start=time.monotonic()
 for ci,c in enumerate(cases):
  a=np.asarray(c["known_a"]);tc=tcmask[ci];tac=masks(a,t,fold)["selected"];both=tc|tac;only=tac&~tc;mix=mixmask[ci]
  assert not both[a].any()
  zero=np.zeros(len(x));one=np.ones(len(x));half=.5*tc
  rnd=np.zeros(len(x),dtype=bool);eligible=np.flatnonzero(~tc);eligible=eligible[~np.isin(eligible,a)]
  rnd[np.random.default_rng(20261112).choice(eligible,size=int(only.sum()),replace=False)]=True
  conditions={"zero":(zero,one),"tc-soft":(half,1-half),"tc-positive":(tc.astype(float),1-tc.astype(float)),"tc-abstain":(zero,1-tc.astype(float)),
   "tactic-soft":(.5*tac,1-.5*tac),"tc-tactic-rank-soft":(.5*mix,1-.5*mix),"union-soft":(.5*both,1-.5*both),
   "tc-soft-tactic-abstain":(half,1-half-only),"tc-positive-tactic-abstain":(tc.astype(float),1-tc.astype(float)-only),
   "tc-soft-random-abstain":(half,1-half-rnd)}
  current=score_mixed(x,q,a,conditions,location_probability=half if n in cfg["location_sources"] else None)
  for name in list(current):
   if name not in ["native","zero"]:current[name+"-plus-tc"]=.5*native[ci].astype(float)+.5*current[name].astype(float)
  for name,v in current.items():values.setdefault(name,[]).append(v)
  stats.append({"case":c["id"],"tc_H":int(tc.sum()),"tactic_only_H":int(only.sum()),"union_H":int(both.sum()),"zero_max_difference":float(np.abs(current["zero"]-current["native"]).max())})
  gc.collect();torch.cuda.empty_cache();print("MIXED_CASE",n,ci+1,len(cases),round(time.monotonic()-start,1),flush=True)
 np.savez_compressed(out/"scores.npz",**{k:np.stack(v) for k,v in values.items()})
 (out/"receipt.json").write_text(json.dumps({"protocol":p,"dataset":n,"case_indices":indices.tolist(),"case_ids":[c["id"] for c in cases],"known_a":[c["known_a"] for c in cases],
  "config":cfg,"target_updates":0,"evaluation_read":False,"seconds":time.monotonic()-start,"diagnostics":stats},indent=2)+"\n")
 print("MIXED_SEALED",n,flush=True)
