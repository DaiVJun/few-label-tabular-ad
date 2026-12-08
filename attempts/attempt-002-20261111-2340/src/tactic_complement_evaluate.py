"""Offline equal three-branch development combinations, no source or target fitting."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
from src.baselines.run import load_scores
cfg=json.loads((A/"configs/tactic-complement-pilot.json").read_text());rows=[]
def rank(v):return np.rint(2*rankdata(v,method="average")-1).astype(np.int64)
for item in cfg["sources"]:
 p,n=item["protocol"],item["dataset"];path=ROOT/"artifacts/runs"/A.name/"mixed-vote/pilot"/p/n
 r=json.loads((path/"receipt.json").read_text());idx=r["case_indices"];cases=load_cases(p,n)
 assert r["known_a"]==[cases[i]["known_a"] for i in idx]
 with np.load(project_path(dataset(p,n)["evaluation"]),allow_pickle=False) as f:y=f["test_y"]
 with np.load(path/"scores.npz",allow_pickle=False) as f:v={k:f[k] for k in f.files}
 for m in ["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]:
  score=load_scores(p,n,m);v[m]=np.broadcast_to(score,(len(idx),len(score))) if score.ndim==1 else score[idx]
 for ci,i in enumerate(idx):
  tc,pu,pfn=v["tabicl"][ci].astype(float),v["tactic-noisy"][ci].astype(float),v["tabpfn3"][ci].astype(float)
  values={k:v[k][ci] for k in ["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]}
  values["native-pair"]=(tc+pfn)/2
  for name in ["native"]+cfg["candidates"]:
   z=v[name][ci].astype(float)
   values[name+"-triple-prob"]=(tc+pu+z)/3
   values[name+"-triple-rank"]=(rank(tc)+rank(pu)+rank(z))/3
  for m,z in values.items():rows.append({"protocol":p,"dataset":n,"case":cases[i]["id"],"method":m,"global_ap":average_precision_score(y,z)})
out=A/"results/tactic-complement/pilot";out.mkdir(parents=True,exist_ok=True)
d=pd.DataFrame(rows);d.to_csv(out/"by-case.csv",index=False);s=d.groupby(["protocol","dataset","method"],as_index=False).global_ap.mean();s.to_csv(out/"by-source.csv",index=False)
w=s.pivot(index=["protocol","dataset"],columns="method",values="global_ap");w["strong-native-envelope"]=w[["tabicl","tabicl-16","tabpfn3"]].max(1);w["six-baseline-envelope"]=w[["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]].max(1)
records=[]
for group in ["ALL","vote-confirmation-v1","coverage-confirmation-v1","meta-confirmation-v1"]:
 z=w if group=="ALL" else w[w.index.get_level_values(0)==group]
 for m in w:
  if "-triple-" not in m:continue
  for ref in ["tabicl","tabpfn3","iclad-port-20a","tactic-noisy","native-pair","native-triple-prob","native-triple-rank","strong-native-envelope","six-baseline-envelope"]:
   delta=(z[m]-z[ref]).to_numpy();records.append({"group":group,"method":m,"reference":ref,"sources":len(delta),"wins":int((delta>1e-9).sum()),"mean_delta_ap":delta.mean(),"median_delta_ap":np.median(delta)})
r=pd.DataFrame(records);r.to_csv(out/"comparisons.csv",index=False)
print(r[(r.group=="ALL") & r.reference.isin(["tabicl","tabpfn3","tactic-noisy","native-triple-prob","strong-native-envelope","six-baseline-envelope"])].round(6).to_string(index=False))
