"""Offline historical development: coverage conditions and matched whole-task selector."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,load_cases,project_path
from evaluation_metrics import anomaly_metrics
cfg=json.loads((A/"configs/meta-stacking.json").read_text())
out=A/"results/meta-score/cross-source";d=pd.read_csv(out/"by-case.csv");conditions=[];selector=[]
for s in cfg["sources"]:
    protocol,name=s["protocol"],s["dataset"];entry=dataset(protocol,name)
    with np.load(project_path(entry["evaluation"]),allow_pickle=False) as f:y,typ,ct=f["test_y"],f["test_type"],f["train_type"]
    positive=set(typ[y==1]);cases=load_cases(protocol,name)
    with np.load(ROOT/"artifacts/runs"/A.name/"meta-score/selector-cross-source"/protocol/name/"scores.npz",allow_pickle=False) as f:pred=f["score"]
    for ci,c in enumerate(cases):
        known=set(ct[c["known_a"]]);covered=len(known&positive)
        regime="binary" if len(positive)==1 else ("all-types" if positive<=known else ("single-type" if len(known)==1 else "partial-types"))
        conditions.append({"protocol":protocol,"dataset":name,"case":c["id"],"regime":regime})
        selector.append({"protocol":protocol,"dataset":name,"case":c["id"],"method":"task-selector",**anomaly_metrics(y,pred[ci],typ,known)})
selector=pd.DataFrame(selector);selector.to_csv(out/"selector-by-case.csv",index=False)
d=pd.concat([d[d.method!="task-selector"],selector],ignore_index=True)
c=pd.DataFrame(conditions);z=d.merge(c,on=["protocol","dataset","case"],validate="many_to_one")
columns=["global_ap","covered_ap","outside_ap","auroc"]
g=z.groupby(["dataset","regime","method"],as_index=False)[columns].mean();g.to_csv(out/"by-source-regime.csv",index=False)
rows=[]
for regime,part in g.groupby("regime"):
    for metric in ["global_ap","covered_ap","outside_ap"]:
        w=part.pivot(index="dataset",columns="method",values=metric)
        for r in ["tabicl","tabicl-16","tabpfn3","native-pair","minimal-foundations","minimal-point","linear-no-state","task-selector"]:
            delta=(w["plain-no-state"]-w[r]).dropna()
            if not len(delta):continue
            rows.append({"regime":regime,"metric":metric,"reference":r,"sources":len(delta),
                "wins":int((delta>1e-9).sum()),"ties":int((delta.abs()<=1e-9).sum()),"mean_delta":delta.mean(),"median_delta":delta.median()})
pd.DataFrame(rows).to_csv(out/"regime-comparisons.csv",index=False)
source=d.groupby(["dataset","method"],as_index=False)[columns].mean().pivot(index="dataset",columns="method",values="global_ap")
delta=source["plain-no-state"]-source["task-selector"]
pd.DataFrame([{"reference":"task-selector","sources":len(delta),"wins":int((delta>1e-9).sum()),"mean_delta_ap":delta.mean(),"median_delta_ap":delta.median()}]).to_csv(out/"selector-comparison.csv",index=False)
print("DEVELOPMENT_SELECTOR",len(delta),int((delta>1e-9).sum()),delta.mean(),delta.median())
print(pd.DataFrame(rows).query("metric=='global_ap' and reference in ['tabicl','tabpfn3','native-pair','minimal-foundations']").to_string(index=False))
