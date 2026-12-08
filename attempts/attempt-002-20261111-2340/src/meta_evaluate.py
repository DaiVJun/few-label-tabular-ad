"""Offline grouped-development evaluation for source-trained score ensembles."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
from src.baselines.run import load_scores
from evaluation_metrics import anomaly_metrics
A=Path(__file__).resolve().parents[1];cfg=json.loads((A/"configs/meta-stacking.json").read_text())
RUN=ROOT/"artifacts/runs"/A.name/"meta-score/cross-source";rows=[]
baselines=["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]
for item in cfg["sources"]:
    protocol,name,panel=item["protocol"],item["dataset"],item["panel"];entry=dataset(protocol,name)
    with np.load(project_path(entry["evaluation"]),allow_pickle=False) as f:y,typ,ct=f["test_y"],f["test_type"],f["train_type"]
    with np.load(RUN/protocol/name/"scores.npz",allow_pickle=False) as f:values={k:f[k] for k in f.files}
    extra=ROOT/"artifacts/runs"/A.name/"meta-score/cross-source-plain"/protocol/name/"scores.npz"
    if extra.exists():
        with np.load(extra,allow_pickle=False) as f:values.update({k:f[k] for k in f.files})
    extra=ROOT/"artifacts/runs"/A.name/"meta-score/cross-source-minimal"/protocol/name/"scores.npz"
    if extra.exists():
        with np.load(extra,allow_pickle=False) as f:values.update({k:f[k] for k in f.files})
    selector=ROOT/"artifacts/runs"/A.name/"meta-score/selector-cross-source"/protocol/name/"scores.npz"
    if selector.exists():
        with np.load(selector,allow_pickle=False) as f:values["task-selector"]=f["score"]
    values.update({m:load_scores(protocol,name,m) for m in baselines})
    with np.load(ROOT/"artifacts/runs"/A.name/"family-balance"/panel/protocol/name/"scores.npz",allow_pickle=False) as f:
        values["family-soft"]=f["family-soft"];values["native-pair"]=f["native-foundation-prob"]
    for m,matrix in values.items():
        for i,c in enumerate(load_cases(protocol,name)):
            s=matrix if matrix.ndim==1 else matrix[i]
            rows.append({"protocol":protocol,"dataset":name,"case":c["id"],"method":m,**anomaly_metrics(y,s,typ,set(ct[c["known_a"]]))})
d=pd.DataFrame(rows);src=d.groupby(["protocol","dataset","method"],as_index=False)[["global_ap","covered_ap","outside_ap","auroc"]].mean()
out=A/"results/meta-score/cross-source";out.mkdir(parents=True,exist_ok=True)
d.to_csv(out/"by-case.csv",index=False);src.to_csv(out/"by-source.csv",index=False)
w=src.pivot(index=["protocol","dataset"],columns="method",values="global_ap");records=[]
refs={m:w[m] for m in baselines+["native-pair","family-soft","permuted","plain-head","no-state","no-teacher","point","logit-only","linear"]}
refs["stronger-native-envelope"]=w[["tabicl-16","tabpfn3"]].max(axis=1)
for m in [k for k in w if k not in baselines+["native-pair","family-soft"]]:
    for r,s in refs.items():
        delta=w[m]-s
        records.append({"candidate":m,"reference":r,"sources":len(delta),"wins":int((delta>1e-9).sum()),"ties":int((delta.abs()<=1e-9).sum()),
                        "mean_delta_ap":delta.mean(),"median_delta_ap":delta.median()})
pd.DataFrame(records).to_csv(out/"comparisons.csv",index=False)
print(pd.DataFrame(records).query("reference in ['tabicl','tabpfn3','native-pair','family-soft']").to_string(index=False))
print("DEVELOPMENT_ONLY",len(w),"sources, allA cases grouped bysource; these results may guide selection, not independent confirmation")
