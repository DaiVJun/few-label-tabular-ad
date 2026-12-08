"""Offline paired evidence for the fixed family-balanced method; no detector imports."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,load_cases,project_path
from src.baselines.run import load_scores
from evaluation_metrics import anomaly_metrics
A=Path(__file__).resolve().parents[1];MAIN="family-soft";PANELS=["state-confirmation","family-confirmation"]
OUT=A/"results/family-analysis";OUT.mkdir(parents=True,exist_ok=True)
METRICS=["global_ap","covered_ap","outside_ap","auroc"]
source=pd.concat([pd.read_csv(A/"results/family-balance"/p/"by-source.csv").assign(panel=p) for p in PANELS])
cases=pd.concat([pd.read_csv(A/"results/family-balance"/p/"by-case.csv").assign(panel=p) for p in PANELS])
extras=["rosas","extra-trees","lightgbm","isolation-forest","lof"];extra=[]
for protocol,name,panel in source[["protocol","dataset","panel"]].drop_duplicates().itertuples(index=False,name=None):
    entry=dataset(protocol,name)
    with np.load(project_path(entry["evaluation"]),allow_pickle=False) as f:y,typ,ct=f["test_y"],f["test_type"],f["train_type"]
    for m in extras:
        matrix=load_scores(protocol,name,m)
        for i,c in enumerate(load_cases(protocol,name)):
            score=matrix if matrix.ndim==1 else matrix[i]
            extra.append({"protocol":protocol,"dataset":name,"case":c["id"],"panel":panel,"method":m,
                          **anomaly_metrics(y,score,typ,set(ct[c["known_a"]]))})
extra=pd.DataFrame(extra)
cases=pd.concat([cases,extra],ignore_index=True)
es=extra.groupby(["panel","protocol","dataset","method"],as_index=False)[METRICS].mean()
source=pd.concat([source,es],ignore_index=True)
assert not source.duplicated(["protocol","dataset","method"]).any()
assert not cases.duplicated(["protocol","dataset","case","method"]).any()
source.to_csv(OUT/"by-source.csv",index=False);cases.to_csv(OUT/"by-case.csv",index=False)
comparisons=[]
for cohort,z in [("pre-metric10",source[source.panel=="state-confirmation"]),("pre-model3",source[source.panel=="family-confirmation"]),("combined13",source)]:
    for metric in METRICS:
        w=z.pivot(index=["protocol","dataset"],columns="method",values=metric)
        refs={k:w[k] for k in w if k!=MAIN}
        refs["stronger-native-envelope"]=w[["tabicl-16","tabpfn3"]].max(axis=1)
        refs["strongest-five-envelope"]=w[["tabicl","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]].max(axis=1)
        refs["strongest-expanded-envelope"]=w[["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]+extras].max(axis=1)
        for ref,v in refs.items():
            d=(w[MAIN]-v).dropna().to_numpy()
            if not len(d):continue
            rng=np.random.default_rng(20261112);means=d[rng.integers(0,len(d),size=(20000,len(d)))].mean(1)
            nonzero=d[np.abs(d)>1e-9];lo,hi=np.quantile(means,[.025,.975])
            comparisons.append({"cohort":cohort,"metric":metric,"reference":ref,"sources":len(d),"wins":int((d>1e-9).sum()),
                "ties":int((np.abs(d)<=1e-9).sum()),"mean_delta":d.mean(),"median_delta":np.median(d),
                "source_bootstrap95_low":lo,"source_bootstrap95_high":hi,
                "paired_sign_p":binomtest(int((nonzero>0).sum()),len(nonzero)).pvalue if len(nonzero) else 1.})
pd.DataFrame(comparisons).to_csv(OUT/"comparisons.csv",index=False)
w=cases.pivot(index=["protocol","dataset","case"],columns="method",values="global_ap");arows=[]
for (protocol,name),v in w.groupby(level=[0,1]):
    for ref in ["tabicl","tabpfn3","native-foundation-prob","family-same-budget","family-norm","original-threeway"]:
        d=v[MAIN]-v[ref];arows.append({"protocol":protocol,"dataset":name,"reference":ref,"cases":len(d),
            "wins":int((d>1e-9).sum()),"mean_delta_ap":d.mean(),"min_delta_ap":d.min(),"max_delta_ap":d.max(),"sd_delta_ap":d.std(ddof=0)})
pd.DataFrame(arows).to_csv(OUT/"a-stability.csv",index=False)
meta=[]
for protocol,name,panel in source[["protocol","dataset","panel"]].drop_duplicates().itertuples(index=False,name=None):
    with np.load(project_path(dataset(protocol,name)["evaluation"]),allow_pickle=False) as f:
        cy=f["train_y"] if "train_y" in f else None;ct=f["train_type"];y=f["test_y"];tt=f["test_type"]
    if cy is None:
        assert "reference-normal" in ct;cy=(ct!="reference-normal").astype(int)
    alltypes=set(ct[cy==1])|set(tt[y==1])
    for c in load_cases(protocol,name):
        u=~np.isin(np.arange(len(ct)),c["known_a"]);covered=set(ct[c["known_a"]])
        assert np.all(cy[c["known_a"]]==1)
        regime="binary" if len(alltypes)==1 else "all-types" if len(covered)==len(alltypes) else "single-type" if len(covered)==1 else "partial-types"
        outside=set(tt[y==1])-covered;outside_u=set(ct[(cy==1)&u])-covered
        meta.append({"protocol":protocol,"dataset":name,"case":c["id"],"panel":panel,"a_regime":regime,
                     "covered_types":len(covered),"total_types":len(alltypes),"u_anomaly_rate":float(cy[u].mean()),
                     "outside_query_types":len(outside),"outside_query_types_present_in_u":len(outside&outside_u)})
meta=pd.DataFrame(meta);meta.to_csv(OUT/"context-composition.csv",index=False)
g=cases.merge(meta[["protocol","dataset","case","a_regime"]],on=["protocol","dataset","case"],validate="many_to_one")
gs=g.groupby(["protocol","dataset","a_regime","method"],as_index=False)[METRICS].mean();gs.to_csv(OUT/"by-source-a-regime.csv",index=False)
regime=[]
for r,z in gs.groupby("a_regime"):
    v=z.pivot(index=["protocol","dataset"],columns="method",values="global_ap")
    for ref in ["tabicl","tabpfn3","native-foundation-prob","family-same-budget","family-norm"]:
        d=v[MAIN]-v[ref];regime.append({"a_regime":r,"reference":ref,"sources":len(d),"wins":int((d>1e-9).sum()),
                                       "mean_delta_ap":d.mean(),"median_delta_ap":d.median()})
pd.DataFrame(regime).to_csv(OUT/"a-regime-comparisons.csv",index=False)
dev_panels=["development","confirmation","second-confirmation","fresh","foundation-confirmation","foundation-extension"]
dev=pd.concat([pd.read_csv(A/"results/family-balance"/p/"by-source.csv") for p in dev_panels]).assign(cohort="development54")
confirmed=source.assign(cohort="confirmation13")
both=pd.concat([dev,confirmed],ignore_index=True);both.to_csv(OUT/"all67-by-source.csv",index=False)
rows=[]
for cohort,z in [("development54",dev),("confirmation13",confirmed),("all67-descriptive",both)]:
    v=z.pivot(index=["protocol","dataset"],columns="method",values="global_ap")
    for ref in ["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy","native-foundation-prob"]:
        d=v[MAIN]-v[ref];rows.append({"cohort":cohort,"reference":ref,"sources":len(d),"wins":int((d>1e-9).sum()),
                                    "mean_delta_ap":d.mean(),"median_delta_ap":d.median()})
pd.DataFrame(rows).to_csv(OUT/"cohort-comparisons.csv",index=False)
replay=[]
for protocol,name,panel in source[["protocol","dataset","panel"]].drop_duplicates().itertuples(index=False,name=None):
    entry=dataset(protocol,name);case=load_cases(protocol,name)[0]
    with np.load(project_path(entry["evaluation"]),allow_pickle=False) as f:y,typ,ct=f["test_y"],f["test_type"],f["train_type"]
    with np.load(ROOT/"artifacts/runs"/A.name/"family-replay"/protocol/name/"scores.npz",allow_pickle=False) as f:s=f["score"]
    with np.load(ROOT/"artifacts/runs"/A.name/"family-balance"/panel/protocol/name/"scores.npz",allow_pickle=False) as f:t=f[MAIN][0]
    before=anomaly_metrics(y,t,typ,set(ct[case["known_a"]]))
    after=anomaly_metrics(y,s,typ,set(ct[case["known_a"]]))
    replay.append({"protocol":protocol,"dataset":name,"case":case["id"],"max_score_error":float(np.abs(s-t).max()),
                   "sealed_ap":before["global_ap"],"replay_ap":after["global_ap"],"delta_ap":after["global_ap"]-before["global_ap"]})
pd.DataFrame(replay).to_csv(OUT/"interface-replay-ap.csv",index=False)
print(pd.DataFrame(comparisons).query("metric=='global_ap'").to_string(index=False))
