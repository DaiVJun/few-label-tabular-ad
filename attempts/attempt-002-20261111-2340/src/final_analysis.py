"""Source-level final comparisons, uncertainty, paired controls and A sensitivity."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
from src.baselines.run import load_scores
from evaluation_metrics import anomaly_metrics

ATTEMPT=Path(__file__).resolve().parents[1]
MAIN="dual-native-half"


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--panel",required=True)
    parser.add_argument("--run",default="ensemble-validation");parser.add_argument("--candidate",default=MAIN);args=parser.parse_args()
    main_name=args.candidate
    panels=["second-confirmation","fresh"] if args.panel=="combined" else [args.panel]
    frames=[pd.read_csv(ATTEMPT/"results"/args.run/p/"by-source.csv").assign(panel=p) for p in panels]
    source=pd.concat(frames,ignore_index=True)
    output=ATTEMPT/"results"/("final" if args.run=="ensemble-validation" else args.run+"-analysis")/args.panel;output.mkdir(parents=True,exist_ok=True)
    source.to_csv(output/"by-source.csv",index=False)
    comparisons=[]
    for metric in ["global_ap","covered_ap","outside_ap","auroc"]:
        table=source.pivot(index=["panel","protocol","dataset"],columns="method",values=metric)
        refs={m:table[m] for m in table.columns if m not in [main_name,"native-direct24"]}
        refs["stronger-native-24"]=table[["native-24","tabpfn3"]].max(axis=1)
        refs["strongest-five"]=table[["tabicl","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]].max(axis=1)
        rng=np.random.default_rng(20261112)
        for reference,value in refs.items():
            delta=(table[main_name]-value).dropna().to_numpy()
            if not len(delta):continue
            boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
            lo,hi=np.quantile(boot,[.025,.975])
            comparisons.append({"metric":metric,"reference":reference,"sources":len(delta),"wins":int((delta>1e-9).sum()),
                "ties":int((np.abs(delta)<=1e-9).sum()),"mean_delta":delta.mean(),"median_delta":np.median(delta),
                "source_bootstrap_low":lo,"source_bootstrap_high":hi})
    pd.DataFrame(comparisons).to_csv(output/"comparisons.csv",index=False)
    stability=[];maskrows=[];a_rows=[];exchanges=[]
    for p in panels:
        cases=pd.read_csv(ATTEMPT/"results"/args.run/p/"by-case.csv")
        case_table=cases.pivot(index=["protocol","dataset","case"],columns="method",values="global_ap")
        for reference in [v for v in ["tabicl","tabpfn3","native-24","native-random-fusion","tail-native","native-state-pair","native-foundation-rank","native-foundation-prob","matched-native-ensemble","random-state-ensemble","global-state-ensemble","proxy-state-ensemble","foundation-state","reliable-random-state","reverse-reliability-gate","random-position-gate"] if v in case_table]:
            for (protocol,name),g in (case_table[main_name]-case_table[reference]).groupby(level=["protocol","dataset"]):
                a_rows.append({"panel":p,"protocol":protocol,"dataset":name,"reference":reference,
                    "cases":len(g),"case_wins":int((g>1e-9).sum()),"mean_delta":g.mean(),"min_delta":g.min(),"max_delta":g.max()})
        for protocol,name in cases[["protocol","dataset"]].drop_duplicates().itertuples(index=False,name=None):
            entry=dataset(protocol,name)
            with np.load(project_path(entry["evaluation"]),allow_pickle=False) as f:
                y,types,context_types=f["test_y"],f["test_type"],f["train_type"]
                if "train_y" not in f:assert "reference-normal" in context_types
                context_y=f["train_y"] if "train_y" in f else (context_types!="reference-normal").astype(int)
            run=ROOT/"artifacts/runs"/ATTEMPT.name/args.run/p/protocol/name
            with np.load(run/"scores.npz",allow_pickle=False) as f:score=f[main_name]
            with np.load(run/"masks.npz",allow_pickle=False) as f:masks={k:f[k] for k in f.files}
            native=load_scores(protocol,name,"tabicl")
            for i,c in enumerate(load_cases(protocol,name)):
                known=c["known_a"];covered=set(context_types[known]);u=~np.isin(np.arange(len(context_types)),known)
                partitions={"normal":context_y==0,"covered":(context_y==1)&np.isin(context_types,list(covered)),
                            "outside":(context_y==1)&~np.isin(context_types,list(covered))}
                assert np.all(sum(part.astype(int) for part in partitions.values())==1)
                for kind,part in partitions.items():
                    part=part&u
                    if part.any():
                        for mode,mask in masks.items():maskrows.append({"panel":p,"dataset":name,"case":c["id"],"mask":mode,"kind":kind,"rate":mask[i,part].mean()})
                before=(rankdata(native[i])-.5)/len(y);after=(rankdata(score[i])-.5)/len(y)
                base_ap=average_precision_score(y,before)
                exchanges.append({"panel":p,"dataset":name,"case":c["id"],
                    "global_delta":average_precision_score(y,after)-base_ap,
                    "only_anomalies_changed":average_precision_score(y,np.where(y==1,after,before))-base_ap,
                    "only_normals_changed":average_precision_score(y,np.where(y==0,after,before))-base_ap})
            stability_kind={"foundation-validation":"foundation-stability","reliability-gate":"reliability-stability"}.get(args.run)
            repeated=(ROOT/"artifacts/runs"/ATTEMPT.name/stability_kind/protocol/name/"scores.npz") if stability_kind else (ROOT/"artifacts/runs"/ATTEMPT.name/"stability"/p/protocol/name/"scores.npz")
            if repeated.exists():
                with np.load(repeated,allow_pickle=False) as f:
                    for variant in f.files:
                        for i,c in enumerate(load_cases(protocol,name)):
                            values=anomaly_metrics(y,f[variant][i],types,set(context_types[c["known_a"]]))
                            stability.append({"panel":p,"protocol":protocol,"dataset":name,"case":c["id"],"variant":variant,**values})
    pd.DataFrame(a_rows).to_csv(output/"a-stability.csv",index=False)
    pd.DataFrame(maskrows).to_csv(output/"mask-by-case.csv",index=False)
    pd.DataFrame(maskrows).groupby(["panel","dataset","mask","kind"],as_index=False)["rate"].mean().to_csv(output/"mask-by-source.csv",index=False)
    pd.DataFrame(exchanges).to_csv(output/"rank-exchange.csv",index=False)
    if stability:
        f=pd.DataFrame(stability);f.to_csv(output/"fold-stability-by-case.csv",index=False)
        f.groupby(["panel","protocol","dataset","variant"],as_index=False)[["global_ap","covered_ap","outside_ap","auroc"]].mean().to_csv(output/"fold-stability-by-source.csv",index=False)
    print(pd.DataFrame(comparisons).query("metric=='global_ap'").to_string(index=False))


if __name__=="__main__":main()
