"""Own-context TabPFN variants; public profiles, checkpoints and caches are never changed."""
import argparse,json,time
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from dual_score import ROOT,ATTEMPT,load_features,load_cases,profiles
from src.baselines.run import predict,load_scores
from ensemble import rank_mean
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=[0,1],required=True);parser.add_argument("--dataset");args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/pfn-bags-pilot.json").read_text());profile=profiles()["methods"]["tabpfn3"]
for item in cfg["sources"][args.shard::2]:
 p,n=item["protocol"],item["dataset"]
 if args.dataset and n!=args.dataset:continue
 out=ROOT/"artifacts/runs"/ATTEMPT.name/"pfn-bags/pilot"/p/n
 if (out/"receipt.json").exists():continue
 out.mkdir(parents=True,exist_ok=True);x,q=load_features(p,n);cases=load_cases(p,n)[:cfg["max_a_cases"]]
 baseline=load_scores(p,n,"tabpfn3")[:len(cases)];values={};started=time.monotonic()
 for ci,c in enumerate(cases):
  a=np.asarray(c["known_a"]);u=np.setdiff1d(np.arange(len(x)),a)
  hashes=pd.util.hash_pandas_object(pd.DataFrame(x[u]),index=False).to_numpy()
  u=u[np.argsort(hashes,kind="stable")];u=u[np.random.default_rng(cfg["sampling_seed"]).permutation(len(u))]
  result={}
  for size,mode in [(64,"diverse"),(64,"same"),(236,"diverse"),(236,"same"),(None,"full")]:
   members=[]
   for b in range(4):
    if size is None:xx=x;known=a
    else:
     take=min(size,len(u));start=b*take if mode=="diverse" else 0;idx=u[(start+np.arange(take))%len(u)]
     xx=np.concatenate([x[a],x[idx]]);known=np.arange(20);assert len(np.unique(idx))==take and not np.intersect1d(a,idx).size
    pp={**profile,"members":1,"seed":20261107+b}
    members.append(predict(xx,q,[{"id":c["id"],"known_a":known.tolist()}],pp,"cuda")[0])
   key="full-split" if size is None else str(size)+"-"+mode
   result[key]=np.mean(np.stack(members).astype(float),axis=0)
  for size in [64,236]:
   result["full-plus-"+str(size)]=.5*baseline[ci].astype(float)+.5*result[str(size)+"-diverse"]
   result["full-rank-"+str(size)]=rank_mean(baseline[ci],result[str(size)+"-diverse"])
  for k,v in result.items():values.setdefault(k,[]).append(v)
  np.savez_compressed(out/"progress.npz",**{k:np.stack(v) for k,v in values.items()})
  print("PFN_BAG_CASE",n,ci+1,len(cases),round(time.monotonic()-started,1),flush=True)
 np.savez_compressed(out/"scores.npz",**{k:np.stack(v) for k,v in values.items()});(out/"progress.npz").unlink(missing_ok=True)
 (out/"receipt.json").write_text(json.dumps({"protocol":p,"dataset":n,"source_config":cfg,"given_a":[c["known_a"] for c in cases],"case_ids":[c["id"] for c in cases],
  "target_updates":0,"evaluation_read":False,"public_profile_changes":{"members":1,"seed":"20261107+b","context":"given20A plus each own sampled U bag"},
  "views_per_condition":4,"seconds":time.monotonic()-started},indent=2)+"\n")
 print("PFN_BAG_SEALED",n,flush=True)
