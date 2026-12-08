"""Two total-value-matched controls declared before opening cold-panel performance."""
import argparse,json,time,gc
import numpy as np
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from dual_score import ROOT,ATTEMPT,load_features,load_cases
from src.baselines.run import load_scores
from pfn_mixed_values import score_mixed
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=range(4),required=True);args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/dual-vote-confirmation.json").read_text());control=json.loads((ATTEMPT/"configs/dual-vote-matched-controls.json").read_text());p=cfg["protocol"]
for n in cfg["gpu_workers"][args.shard]:
 out=ROOT/"artifacts/runs"/ATTEMPT.name/"dual-vote/matched-controls"/p/n
 if (out/"receipt.json").exists():continue
 old=ROOT/"artifacts/runs"/ATTEMPT.name/"dual-vote/confirmation"/p/n;r=json.loads((old/"receipt.json").read_text());cases=load_cases(p,n)
 assert r["case_ids"]==[c["id"] for c in cases] and r["known_a"]==[c["known_a"] for c in cases]
 with np.load(old/"masks.npz",allow_pickle=False) as f:conditional=f["conditional"].astype(bool);outlier=f["outlier"].astype(bool)
 with np.load(old/"scores.npz",allow_pickle=False) as f:reference_native=f["native"]
 x,q=load_features(p,n);native=load_scores(p,n,"tabicl");values={};diag=[];start=time.monotonic()
 for ci,c in enumerate(cases):
  known=np.asarray(c["known_a"]);u=np.setdiff1d(np.arange(len(x)),known);tc=conditional[ci];uncertain=outlier[ci]&~tc;k=int(tc.sum());j=int(uncertain.sum())
  pp=np.zeros(len(x));nn=np.ones(len(x));pp[u]=k/len(u);nn[u]=(len(u)-k-j)/len(u)
  eligible=u[~uncertain[u]];random=np.zeros(len(x),dtype=bool);random[np.random.default_rng(20261112).choice(eligible,k,replace=False)]=True
  conditions={"uniform-all-values":(pp,nn),"matched-random-positive":(random.astype(float),1-random.astype(float)-uncertain)}
  current=score_mixed(x,q,known,conditions)
  error=float(np.abs(current["native"]-reference_native[ci]).max());assert error<1e-5,(n,c["id"],error)
  for name in list(current):
   if name!="native":current[name+"-plus-tc"]=.5*native[ci].astype(float)+.5*current[name].astype(float)
  for name,v in current.items():values.setdefault(name,[]).append(v)
  diag.append({"case":c["id"],"native_replay_max_difference":error,"K":k,"J":j,"uniform_positive_total":float(pp[u].sum()),"uniform_negative_total":float(nn[u].sum()),"matched_random_positive_total":int(random.sum())})
  gc.collect();torch.cuda.empty_cache();print("DUAL_MATCHED_CASE",n,ci+1,len(cases),flush=True)
 out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"scores.npz",**{k:np.stack(v) for k,v in values.items()})
 (out/"receipt.json").write_text(json.dumps({"protocol":p,"dataset":n,"case_ids":[c["id"] for c in cases],"known_a":[c["known_a"] for c in cases],"control":control,"diagnostics":diag,"seconds":time.monotonic()-start,"evaluation_read":False},indent=2)+"\n")
 print("DUAL_MATCHED_SEALED",n,flush=True)
