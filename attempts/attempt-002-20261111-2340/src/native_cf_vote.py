"""Development: current20A native cross-fit U predictions select final-decoder votes."""
import argparse,json,time,gc
import numpy as np
from scipy.stats import rankdata
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from dual_score import ROOT,ATTEMPT,load_features,load_cases,profiles,masks
from src.baselines.run import predict,load_scores
from pfn_vote import score_conditions
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=range(4),required=True);args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/native-cf-vote-pilot.json").read_text())
def native_risks(x,a,method):
 u=np.setdiff1d(np.arange(len(x)),a);folds=np.array_split(np.random.default_rng(20261108).permutation(u),2)
 raw=np.full(len(x),np.nan);rank=np.full(len(x),np.nan)
 for k,held in enumerate(folds):
  support=np.concatenate([a,folds[1-k]]);case={"id":"same-given20a","known_a":list(range(20))}
  profile={**profiles()["methods"][method],"members":2,"seed":20261107+k}
  raw[held]=predict(x[support],x[held],[case],profile,"cuda")[0]
  rank[held]=(rankdata(raw[held],method="average")-.5)/len(held)
 return raw,rank
for item in cfg["sources"][args.shard::4]:
 p,n=item["protocol"],item["dataset"];out=ROOT/"artifacts/runs"/ATTEMPT.name/"native-cf-vote/pilot"/p/n
 if (out/"receipt.json").exists():continue
 out.mkdir(parents=True,exist_ok=True);x,q=load_features(p,n);allcases=load_cases(p,n);indices=np.unique(np.linspace(0,len(allcases)-1,3,dtype=int));cases=[allcases[i] for i in indices]
 old=ROOT/"artifacts/runs"/ATTEMPT.name/"pfn-vote"/("confirmation" if p=="vote-confirmation-v1" else "development")/p/n
 teacherfile=old/("teacher08.npz" if p=="vote-confirmation-v1" else "teacher.npz")
 with np.load(teacherfile,allow_pickle=False) as f:t,fold=f["score"],f["fold"]
 native,pfn=[load_scores(p,n,m)[indices] for m in ["tabicl","tabpfn3"]];values={};diag=[];risk_arrays=[];start=time.monotonic()
 for ci,c in enumerate(cases):
  a=np.asarray(c["known_a"]);u=np.setdiff1d(np.arange(len(x)),a);tr,tcr=native_risks(x,a,"tabicl");pr,pfr=native_risks(x,a,"tabpfn3")
  tacr=np.full(len(x),np.nan)
  for k in range(2):
   rows=u[fold[u]==k];tacr[rows]=(rankdata(t[rows],method="average")-.5)/len(rows)
  vectors={"tc":tcr,"pfn":pfr,"dual":.5*tcr+.5*pfr,"tc-tactic":.5*tcr+.5*tacr}
  selected={};ties=np.random.default_rng(20261108).permutation(len(u))
  for name,v in vectors.items():
   chosen=u[np.lexsort((ties,-v[u]))[:len(u)//5]];mask=np.isin(np.arange(len(x)),chosen);assert not mask[a].any();selected[name]=mask
  controls=[]
  for name,mask in selected.items():
   controls.extend([(name+"-abstain",mask,1.,False),(name+"-soft",mask,.5,False,True),(name+"-positive",mask,1.,False,True)])
  mm=masks(a,t,fold);controls.extend([("random-abstain",mm["random"],1.,False),("zero",mm["random"],0.,False)])
  current,dd=score_conditions(x,q,a,controls)
  for name in list(current):
   if name not in ["native","zero"]:current[name+"-plus-tc"]=.5*native[ci].astype(float)+.5*current[name].astype(float)
  for name,v in current.items():values.setdefault(name,[]).append(v)
  diag.append({"case":c["id"],"zero_difference":float(np.abs(current["zero"]-current["native"]).max()),"decoder":dd})
  risk_arrays.append({"tc":tr,"pfn":pr,**{name:mask.astype(np.uint8) for name,mask in selected.items()}})
  gc.collect();torch.cuda.empty_cache();print("NATIVE_CF_VOTE_CASE",n,ci+1,len(cases),round(time.monotonic()-start,1),flush=True)
 np.savez_compressed(out/"scores.npz",**{k:np.stack(v) for k,v in values.items()})
 np.savez_compressed(out/"risks.npz",**{k:np.stack([r[k] for r in risk_arrays]) for k in risk_arrays[0]})
 (out/"receipt.json").write_text(json.dumps({"protocol":p,"dataset":n,"case_indices":indices.tolist(),"case_ids":[c["id"] for c in cases],"known_a":[c["known_a"] for c in cases],
  "config":cfg,"target_updates":0,"evaluation_read":False,"seconds":time.monotonic()-start,"diagnostics":diag,
  "teacher_context":"same20A plus oppositeUfold asproxy0; heldU neverin own context; native2members per fold, seeds07+k; no extra confirmed labels"},indent=2)+"\n")
 print("NATIVE_CF_VOTE_SEALED",n,flush=True)
