"""Separate offline pilot evaluation; all97sources must be sealed before any truth opens."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
from src.baselines.run import load_scores
cfg=json.loads((A/"configs/native-cf-vote-pilot.json").read_text());run=ROOT/"artifacts/runs"/A.name/"native-cf-vote/pilot";rows=[]
for item in cfg["sources"]:assert (run/item["protocol"]/item["dataset"]/"receipt.json").exists(),item["dataset"]
for item in cfg["sources"]:
 p,n=item["protocol"],item["dataset"];path=run/p/n;receipt=json.loads((path/"receipt.json").read_text());idx=np.asarray(receipt["case_indices"]);cases=load_cases(p,n)
 assert receipt["case_ids"]==[cases[i]["id"] for i in idx] and receipt["known_a"]==[cases[i]["known_a"] for i in idx]
 with np.load(project_path(dataset(p,n)["evaluation"]),allow_pickle=False) as f:y=f["test_y"]
 with np.load(path/"scores.npz",allow_pickle=False) as f:values={k:f[k] for k in f.files}
 values.update({m:load_scores(p,n,m)[idx] for m in ["tabicl","tabicl-16","tabpfn3"]})
 values["native-pair"]=.5*values["tabicl"].astype(float)+.5*values["tabpfn3"].astype(float)
 values["private-native-pair"]=.5*values["tabicl"].astype(float)+.5*values["native"].astype(float)
 old=ROOT/"artifacts/runs"/A.name/"pfn-vote"/("confirmation" if p=="vote-confirmation-v1" else "development")/p/n
 with np.load(old/"scores.npz",allow_pickle=False) as f:
  values["old-tactic-abstain"]=f["risk-zero"][idx]
  values["old-tactic-plus-tc"]=.5*values["tabicl"].astype(float)+.5*f["risk-zero"][idx].astype(float)
 for method,matrix in values.items():
  for ci,i in enumerate(idx):rows.append({"protocol":p,"dataset":n,"case":cases[i]["id"],"method":method,"global_ap":average_precision_score(y,matrix[ci])})
out=A/"results/native-cf-vote/pilot";out.mkdir(parents=True,exist_ok=True);d=pd.DataFrame(rows);d.to_csv(out/"by-case.csv",index=False)
s=d.groupby(["dataset","method"],as_index=False).global_ap.mean();s.to_csv(out/"by-source.csv",index=False);w=s.pivot(index="dataset",columns="method",values="global_ap")
records=[]
for m in w:
 if m in ["tabicl","tabicl-16","tabpfn3","native-pair","private-native-pair","native","zero"]:continue
 for r in ["tabicl","tabicl-16","tabpfn3","native-pair","private-native-pair","old-tactic-plus-tc","random-abstain-plus-tc"]:
  delta=w[m]-w[r];records.append({"method":m,"reference":r,"sources":len(delta),"wins":int((delta>1e-9).sum()),"mean_delta_ap":delta.mean(),"median_delta_ap":delta.median()})
r=pd.DataFrame(records);r.to_csv(out/"comparisons.csv",index=False)
print(r[r.method.str.endswith("plus-tc") & r.reference.isin(["tabicl","tabpfn3","native-pair"])].round(6).to_string(index=False))
