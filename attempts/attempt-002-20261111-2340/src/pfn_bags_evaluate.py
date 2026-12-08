"""Offline development evaluation, not a fresh confirmation panel."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
from src.baselines.run import load_scores
cfg=json.loads((A/"configs/pfn-bags-pilot.json").read_text());rows=[]
for s in cfg["sources"]:
 p,n=s["protocol"],s["dataset"];path=ROOT/"artifacts/runs"/A.name/"pfn-bags/pilot"/p/n
 assert (path/"receipt.json").exists(),n
 with np.load(project_path(dataset(p,n)["evaluation"]),allow_pickle=False) as f:y=f["test_y"]
 with np.load(path/"scores.npz",allow_pickle=False) as f:values={k:f[k] for k in f.files}
 values.update({m:load_scores(p,n,m)[:cfg["max_a_cases"]] for m in ["tabicl","tabpfn3"]})
 values["native-pair"]=.5*values["tabicl"].astype(float)+.5*values["tabpfn3"].astype(float)
 for m,v in values.items():
  for ci,c in enumerate(load_cases(p,n)[:cfg["max_a_cases"]]):rows.append({"protocol":p,"dataset":n,"case":c["id"],"method":m,"global_ap":average_precision_score(y,v[ci])})
out=A/"results/pfn-bags/pilot";out.mkdir(parents=True,exist_ok=True);d=pd.DataFrame(rows);d.to_csv(out/"by-case.csv",index=False)
s=d.groupby(["dataset","method"],as_index=False).global_ap.mean();s.to_csv(out/"by-source.csv",index=False);w=s.pivot(index="dataset",columns="method",values="global_ap");records=[]
for m in w:
 if m in ["tabicl","tabpfn3","native-pair"]:continue
 for r in ["tabicl","tabpfn3","native-pair","full-split"]:
  z=w[m]-w[r];records.append({"method":m,"reference":r,"sources":len(z),"wins":int((z>1e-9).sum()),"mean_delta_ap":z.mean(),"median_delta_ap":z.median()})
pd.DataFrame(records).to_csv(out/"comparisons.csv",index=False)
print(pd.DataFrame(records).query("reference=='tabpfn3'").to_string(index=False))
