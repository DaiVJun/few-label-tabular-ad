"""Offline evidence for the frozen ten-source soft-state confirmation."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,load_cases,project_path
from src.baselines.run import load_scores
from evaluation_metrics import anomaly_metrics

ATTEMPT=Path(__file__).resolve().parents[1]
path=ATTEMPT/"results/contrast-validation/state-confirmation"
source=pd.read_csv(path/"by-source.csv");cases=pd.read_csv(path/"by-case.csv")
controls=ATTEMPT/"results/contrast-readout-controls/state-confirmation"
control_methods=["state-marginal-native-order","state-order-native-marginal"]
extra_source=pd.read_csv(controls/"by-source.csv");extra_cases=pd.read_csv(controls/"by-case.csv")
source=pd.concat([source,extra_source[extra_source.method.isin(control_methods)]],ignore_index=True)
cases=pd.concat([cases,extra_cases[extra_cases.method.isin(control_methods)]],ignore_index=True)
wide=source.pivot(index=["protocol","dataset"],columns="method",values="global_ap")
main="contrast-state"
comparisons=[]
for key in wide:
    if key==main:continue
    delta=(wide[main]-wide[key]).to_numpy();rng=np.random.default_rng(20261112)
    means=delta[rng.integers(0,len(delta),size=(20000,len(delta)))].mean(1)
    nonzero=delta[np.abs(delta)>1e-9]
    comparisons.append({"reference":key,"datasets":len(delta),"wins":int((delta>1e-9).sum()),"losses":int((delta< -1e-9).sum()),
        "ties":int((np.abs(delta)<=1e-9).sum()),"mean_delta_ap":delta.mean(),"median_delta_ap":np.median(delta),
        "mean_bootstrap95_low":np.quantile(means,.025),"mean_bootstrap95_high":np.quantile(means,.975),
        "paired_sign_p_two_sided":binomtest(int((nonzero>0).sum()),len(nonzero)).pvalue if len(nonzero) else 1.})
pd.DataFrame(comparisons).to_csv(path/"paired-comparisons.csv",index=False)
a=cases.pivot(index=["protocol","dataset","case"],columns="method",values="global_ap")
arows=[]
for (protocol,name),v in a.groupby(level=[0,1]):
    for ref in ["tabicl","tabpfn3","native-foundation-prob","same-budget-native","matched-norm"]:
        d=v[main]-v[ref]
        arows.append({"protocol":protocol,"dataset":name,"reference":ref,"cases":len(v),"wins":int((d>1e-9).sum()),
            "mean_delta_ap":d.mean(),"worst_case_delta_ap":d.min(),"best_case_delta_ap":d.max(),"sd_delta_ap":d.std(ddof=0)})
pd.DataFrame(arows).to_csv(path/"a-stability.csv",index=False)
stability=[]
for m in ["contrast-quarter","contrast-three-quarter","view-seed08","view-seed09"]:
    for b in ["tabicl","tabpfn3",main]:
        d=wide[m]-wide[b]
        stability.append({"candidate":m,"reference":b,"datasets":len(d),"wins":int((d>1e-9).sum()),
                          "mean_delta_ap":d.mean(),"median_delta_ap":d.median()})
pd.DataFrame(stability).to_csv(path/"stability.csv",index=False)
# Type partitions and context composition are post-hoc diagnostics only.
type_rows=[]
for metric in ["covered_ap","outside_ap","auroc"]:
    w=source.pivot(index=["protocol","dataset"],columns="method",values=metric)
    for b in ["tabicl","tabpfn3","native-foundation-prob","same-budget-native","origin-half","matched-norm","class-center"]:
        delta=(w[main]-w[b]).dropna()
        if len(delta):
            type_rows.append({"metric":metric,"reference":b,"datasets":len(delta),"wins":int((delta>1e-9).sum()),
                              "mean_delta":delta.mean(),"median_delta":delta.median()})
pd.DataFrame(type_rows).to_csv(path/"type-comparisons.csv",index=False)
composition=[]
for protocol,name in wide.index:
    entry=dataset(protocol,name)
    with np.load(project_path(entry["evaluation"]),allow_pickle=False) as f:
        train_type=f["train_type"];y=f["test_y"];test_type=f["test_type"]
        if "train_y" not in f:assert "reference-normal" in train_type
        train_y=f["train_y"] if "train_y" in f else (train_type!="reference-normal").astype(int)
    for c in load_cases(protocol,name):
        u=~np.isin(np.arange(len(train_y)),c["known_a"]);covered=set(train_type[c["known_a"]])
        all_types=set(train_type[train_y==1])|set(test_type[y==1])
        assert np.all(train_y[c["known_a"]]==1)
        regime="binary" if len(all_types)==1 else "all-types" if len(covered)==len(all_types) else "single-type" if len(covered)==1 else "partial-types"
        outside_query=set(test_type[y==1])-covered
        outside_u=set(train_type[(train_y==1)&u])-covered
        composition.append({"protocol":protocol,"dataset":name,"case":c["id"],"a_regime":regime,"covered_types":len(covered),"total_anomaly_types":len(all_types),
          "outside_query_types":len(outside_query),"outside_query_types_present_in_u":len(outside_query&outside_u),"u_rows":int(u.sum()),
          "u_anomaly_rate":float(train_y[u].mean()),"u_covered_rate":float(((train_y==1)&np.isin(train_type,list(covered)))[u].mean()),
          "u_outside_rate":float(((train_y==1)&~np.isin(train_type,list(covered)))[u].mean()),"query_positive_rate":float(y.mean())})
meta=pd.DataFrame(composition);meta.to_csv(path/"context-composition-by-case.csv",index=False)
regime_cases=cases.merge(meta[["protocol","dataset","case","a_regime"]],on=["protocol","dataset","case"],validate="many_to_one")
regime_source=regime_cases.groupby(["protocol","dataset","a_regime","method"],as_index=False)[["global_ap","covered_ap","outside_ap","auroc"]].mean()
regime_source.to_csv(path/"by-source-a-regime.csv",index=False)
regime_rows=[]
for regime,z in regime_source.groupby("a_regime"):
    w=z.pivot(index=["protocol","dataset"],columns="method",values="global_ap")
    for b in ["tabicl","tabpfn3","native-foundation-prob","same-budget-native","matched-norm"]:
        d=w[main]-w[b];regime_rows.append({"a_regime":regime,"reference":b,"datasets":len(d),"wins":int((d>1e-9).sum()),
                                        "mean_delta_ap":d.mean(),"median_delta_ap":d.median()})
pd.DataFrame(regime_rows).to_csv(path/"a-regime-comparisons.csv",index=False)

# Supplementary baselines are evaluated only after all their public runs finish.
extras=["rosas","extra-trees","lightgbm","isolation-forest","lof"]
extra_rows=[]
for protocol,name in wide.index:
    entry=dataset(protocol,name)
    with np.load(project_path(entry["evaluation"]),allow_pickle=False) as f:
        y,kinds,train_type=f["test_y"],f["test_type"],f["train_type"]
    for m in extras:
        matrix=load_scores(protocol,name,m)
        for i,case in enumerate(load_cases(protocol,name)):
            s=matrix if matrix.ndim==1 else matrix[i]
            metrics=anomaly_metrics(y,s,kinds,set(train_type[case["known_a"]]))
            extra_rows.append({"protocol":protocol,"dataset":name,"case":case["id"],"method":m,**metrics})
extra=pd.DataFrame(extra_rows);extra.to_csv(path/"expanded-by-case.csv",index=False)
es=extra.groupby(["protocol","dataset","method"],as_index=False)[["global_ap","covered_ap","outside_ap","auroc"]].mean()
es.to_csv(path/"expanded-by-source.csv",index=False)
ew=es.pivot(index=["protocol","dataset"],columns="method",values="global_ap");excomp=[]
for m in extras:
    d=wide[main]-ew[m];excomp.append({"reference":m,"datasets":len(d),"wins":int((d>1e-9).sum()),"mean_delta_ap":d.mean(),"median_delta_ap":d.median()})
pd.DataFrame(excomp).to_csv(path/"expanded-comparisons.csv",index=False)
# Development and confirmation remain explicitly distinct.
panels=["development","confirmation","second-confirmation","fresh","foundation-confirmation","foundation-extension"]
dev=pd.concat([pd.read_csv(ATTEMPT/"results/state-readout-contrast"/p/"by-source.csv") for p in panels])
dev=dev[dev.method.isin(["contrast-half-prob","tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy","native-foundation-prob"])]
dev.loc[dev.method=="contrast-half-prob","method"]=main
dev["cohort"]="development54"
confirmed=source.copy();confirmed["cohort"]="confirmation10"
both=pd.concat([dev,confirmed],ignore_index=True)
out=ATTEMPT/"results/soft-state-summary";out.mkdir(parents=True,exist_ok=True);both.to_csv(out/"by-source.csv",index=False)
allrows=[]
for cohort,v in [("development54",dev),("confirmation10",confirmed),("all64-descriptive",both)]:
    w=v.pivot(index=["protocol","dataset"],columns="method",values="global_ap")
    for b in ["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy","native-foundation-prob"]:
        d=w[main]-w[b];allrows.append({"cohort":cohort,"reference":b,"datasets":len(d),"wins":int((d>1e-9).sum()),
            "mean_delta_ap":d.mean(),"median_delta_ap":d.median()})
pd.DataFrame(allrows).to_csv(out/"comparisons.csv",index=False)
replays=[]
for protocol,name in wide.index:
    entry=dataset(protocol,name)
    with np.load(project_path(entry["evaluation"]),allow_pickle=False) as f:y=f["test_y"];kinds=f["test_type"];train_type=f["train_type"]
    case=load_cases(protocol,name)[0]
    replay=ROOT/"artifacts/runs"/ATTEMPT.name/"contrast-replay"/protocol/name/"scores.npz"
    with np.load(replay,allow_pickle=False) as f:score=f["score"]
    with np.load(ROOT/"artifacts/runs"/ATTEMPT.name/"contrast-validation/state-confirmation"/protocol/name/"scores.npz",allow_pickle=False) as f:sealed=f[main][0]
    current=anomaly_metrics(y,score,kinds,set(train_type[case["known_a"]]))
    before=anomaly_metrics(y,sealed,kinds,set(train_type[case["known_a"]]))
    replays.append({"protocol":protocol,"dataset":name,"case":case["id"],"global_ap_before":before["global_ap"],"global_ap_replay":current["global_ap"],
                    "global_ap_difference":current["global_ap"]-before["global_ap"],"max_score_error":float(np.abs(score-sealed).max())})
pd.DataFrame(replays).to_csv(path/"interface-replay-ap.csv",index=False)
print(pd.DataFrame(comparisons).to_string(index=False))
print(pd.DataFrame(excomp).to_string(index=False))
