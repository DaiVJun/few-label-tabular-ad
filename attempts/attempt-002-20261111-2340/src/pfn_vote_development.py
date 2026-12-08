"""Development pilot of query-dependent removal of uncertain negative support votes."""
import argparse,json,time,gc
import numpy as np
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from dual_score import ROOT,ATTEMPT,load_features,load_cases,teacher_scores,masks
from pfn_vote import score_conditions
from src.baselines.run import load_scores
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=range(4),required=True);parser.add_argument("--dataset");args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/pfn-vote-development.json").read_text())
for s in cfg["sources"][args.shard::4]:
 p,n=s["protocol"],s["dataset"]
 if args.dataset and n!=args.dataset:continue
 out=ROOT/"artifacts/runs"/ATTEMPT.name/"pfn-vote/development"/p/n
 if (out/"receipt.json").exists():continue
 out.mkdir(parents=True,exist_ok=True);x,q=load_features(p,n);cases=load_cases(p,n)
 t,fold=teacher_scores(x,out/"teacher.npz");values={};diagnostics=[];selected=[];random=[];start=time.monotonic()
 expected=load_scores(p,n,"tabpfn3")[:len(cases)]
 for ci,c in enumerate(cases):
  a=np.asarray(c["known_a"]);mm=masks(a,t,fold);selected.append(mm["selected"]);random.append(mm["random"])
  controls=[("zero",mm["selected"],0.,False),("risk-half",mm["selected"],.5,False),("risk-zero",mm["selected"],1.,False),
   ("random-half",mm["random"],.5,False),("random-zero",mm["random"],1.,False),("uniform-half",mm["selected"],.5,True),("uniform-zero",mm["selected"],1.,True)]
  current,diag=score_conditions(x,q,a,controls)
  for k,v in current.items():values.setdefault(k,[]).append(v)
  diagnostics.append({"case":c["id"],"native_cache_max_difference":float(np.abs(expected[ci]-current["native"]).max()),
   "zero_intervention_max_difference":float(np.abs(current["native"]-current["zero"]).max()),"decoder":diag})
  np.savez_compressed(out/"progress.npz",**{k:np.stack(v) for k,v in values.items()})
  gc.collect();torch.cuda.empty_cache()
  print("PFN_VOTE_CASE",n,ci+1,len(cases),flush=True)
 np.savez_compressed(out/"masks.npz",selected=np.stack(selected),random=np.stack(random));np.savez_compressed(out/"scores.npz",**{k:np.stack(v) for k,v in values.items()});(out/"progress.npz").unlink(missing_ok=True)
 (out/"receipt.json").write_text(json.dumps({"protocol":p,"dataset":n,"case_ids":[c["id"] for c in cases],"known_a":[c["known_a"] for c in cases],"recipe":cfg,
  "target_updates":0,"evaluation_read":False,"seconds":time.monotonic()-start,"diagnostics":diagnostics},indent=2)+"\n")
 print("PFN_VOTE_SEALED",n,flush=True)
