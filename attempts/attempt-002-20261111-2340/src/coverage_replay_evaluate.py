"""Separate offline seed and fresh-interface confirmation diagnostics."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
cfg=json.loads((A/"configs/coverage-confirmation-sources.json").read_text());run=ROOT/"artifacts/runs"/A.name
rows=[];replay=[]
for item in cfg["sources"]:
 p,n=cfg["protocol"],item["dataset"];cases=load_cases(p,n)
 with np.load(project_path(dataset(p,n)["evaluation"]),allow_pickle=False) as f:y=f["test_y"]
 path=run/"coverage-score/backbone-seed08"/p/n
 assert (path/"receipt.json").exists(),n
 with np.load(path/"scores.npz",allow_pickle=False) as f:
  for m in f.files:
   for ci,c in enumerate(cases):rows.append({"dataset":n,"case":c["id"],"method":m,"global_ap":average_precision_score(y,f[m][ci])})
 with np.load(run/"coverage-replay"/p/n/"scores.npz",allow_pickle=False) as f:actual=f["score"]
 with np.load(run/"coverage-score/confirmation"/p/n/"scores.npz",allow_pickle=False) as f:cached=f["held-point"][0]
 replay.append({"dataset":n,"case":cases[0]["id"],"cached_ap":average_precision_score(y,cached),"fresh_ap":average_precision_score(y,actual),
  "delta_ap":average_precision_score(y,actual)-average_precision_score(y,cached),"changed_queries":int((actual!=cached).sum())})
out=A/"results/coverage-score/replay";out.mkdir(parents=True,exist_ok=True)
d=pd.DataFrame(rows);d.to_csv(out/"backbone-seed08-by-case.csv",index=False)
s=d.groupby(["dataset","method"],as_index=False).global_ap.mean();s.to_csv(out/"backbone-seed08-by-source.csv",index=False)
w=s.pivot(index="dataset",columns="method",values="global_ap")
summary=[]
for r in ["tabicl","tabpfn3","native-pair"]:
 z=w["held-point"]-w[r];summary.append({"reference":r,"sources":len(z),"wins":int((z>1e-9).sum()),"mean_delta_ap":z.mean(),"median_delta_ap":z.median()})
pd.DataFrame(summary).to_csv(out/"backbone-seed08-comparisons.csv",index=False)
pd.DataFrame(replay).to_csv(out/"fresh-interface.csv",index=False)
print("SEED08",summary);print("FRESH_REPLAY",replay)
