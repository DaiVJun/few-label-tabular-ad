"""Current full-development mechanism interpretation; never opens the new continuous panel."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
cfg=json.loads((A/"configs/mixed-vote-full-development.json").read_text());regimes=[];rates=[]
def top(known,score,folds):
 u=np.setdiff1d(np.arange(len(score)),known);rank=np.zeros(len(score))
 for held in folds:rank[held]=(rankdata(score[held],method="average")-.5)/len(held)
 ties=np.random.default_rng(20261108).permutation(len(u));chosen=u[np.lexsort((ties,-rank[u]))[:len(u)//5]]
 return np.isin(np.arange(len(score)),chosen)
for item in cfg["sources"]:
 p,n=item["protocol"],item["dataset"];cases=load_cases(p,n)
 with np.load(project_path(dataset(p,n)["evaluation"]),allow_pickle=False) as f:
  ct=f["train_type"];cy=f["train_y"] if "train_y" in f.files else (ct!="reference-normal").astype(int)
 alltypes=set(ct[cy==1])
 with np.load(ROOT/"artifacts/runs"/A.name/"mixed-vote/development"/p/n/"teacher.npz",allow_pickle=False) as f:probability=f["probability"]
 old=ROOT/"artifacts/runs"/A.name/"pfn-vote"/("confirmation" if p=="vote-confirmation-v1" else "development")/p/n
 with np.load(old/("teacher08.npz" if p=="vote-confirmation-v1" else "teacher.npz"),allow_pickle=False) as f:t,fid=f["score"],f["fold"]
 for ci,c in enumerate(cases):
  known=np.asarray(c["known_a"]);covered=set(ct[known]);u=np.setdiff1d(np.arange(len(ct)),known)
  regime="binary" if len(alltypes)==1 else ("single-type" if len(covered)==1 else ("all-context-types" if covered==alltypes else "partial-types"))
  regimes.append({"protocol":p,"dataset":n,"case":c["id"],"regime":regime})
  tc=top(known,probability[ci],np.array_split(np.random.default_rng(20261108).permutation(u),2));ta=top(known,t,[u[fid[u]==j] for j in range(2)])
  keep_u=np.ones(len(ct),dtype=bool);keep_u[known]=False
  groups={"normal":keep_u&(cy==0),"covered":keep_u&(cy==1)&np.isin(ct,list(covered)),"outside":keep_u&(cy==1)&~np.isin(ct,list(covered))}
  for group,g in groups.items():
   if not g.any():continue
   rates.append({"dataset":n,"case":c["id"],"regime":regime,"group":group,"rows":int(g.sum()),"conditional_rate":tc[g].mean(),"outlier_rate":ta[g].mean(),"outlier_only_rate":(ta[g]&~tc[g]).mean(),"marked_probability_mean":probability[ci,g].mean()})
out=A/"results/mixed-vote/development";r=pd.DataFrame(regimes);r.to_csv(out/"case-regimes.csv",index=False)
d=pd.read_csv(out/"by-case.csv").merge(r,on=["protocol","dataset","case"],validate="many_to_one")
metrics=["global_ap","covered_ap","outside_ap"];s=d.groupby(["dataset","regime","method"],as_index=False)[metrics].mean();s.to_csv(out/"by-source-regime.csv",index=False)
summary=[];primary="tc-positive-tactic-abstain-plus-tc"
for regime,g in s.groupby("regime"):
 for metric in metrics:
  w=g.pivot(index="dataset",columns="method",values=metric)
  for reference in ["tabicl","tabpfn3","native-pair","tc-positive-plus-tc","tactic-abstain-plus-tc","tc-positive-random-abstain-plus-tc"]:
   delta=(w[primary]-w[reference]).dropna()
   if len(delta):summary.append({"regime":regime,"metric":metric,"reference":reference,"sources":len(delta),"wins":int((delta>1e-9).sum()),"mean_delta":delta.mean(),"median_delta":delta.median()})
ss=pd.DataFrame(summary);ss.to_csv(out/"regime-comparisons.csv",index=False);rd=pd.DataFrame(rates);rd.to_csv(out/"teacher-by-case.csv",index=False);rd.groupby(["dataset","regime","group"],as_index=False).mean(numeric_only=True).to_csv(out/"teacher-by-source-regime.csv",index=False)
print(ss[(ss.metric=="global_ap") & ss.reference.isin(["tabicl","tabpfn3","native-pair"])].round(6).to_string(index=False))
print("RATE_SOURCE_MEAN",rd.groupby(["dataset","group"]).mean(numeric_only=True).groupby("group").mean(numeric_only=True).round(6).to_string())
