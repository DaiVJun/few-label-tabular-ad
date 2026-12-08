"""Source-paired diagnostics after sealed scores; evaluator-only labels."""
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

ATTEMPT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--panel",required=True)
    args=parser.parse_args()
    folder=ATTEMPT/"results/dual-evidence"/args.panel
    source=pd.read_csv(folder/"by-source.csv")
    source_rows=[]
    for metric in ["global_ap","covered_ap","outside_ap","auroc"]:
        table=source.pivot(index=["protocol","dataset"],columns="method",values=metric)
        refs={m:table[m] for m in table.columns if m!="selected-half"}
        if metric=="global_ap":
            refs["stronger-native"]=table[["tabicl-16","tabpfn3"]].max(axis=1)
            refs["strongest-five"]=table[["tabicl","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]].max(axis=1)
        rng=np.random.default_rng(20261111)
        for reference,value in refs.items():
            delta=(table["selected-half"]-value).dropna().to_numpy()
            if not len(delta): continue
            boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
            lower,upper=np.quantile(boot,[.025,.975])
            source_rows.append({"metric":metric,"reference":reference,"sources":len(delta),
                "wins":int((delta>1e-9).sum()),"mean_delta":delta.mean(),"median_delta":np.median(delta),
                "source_bootstrap_low":lower,"source_bootstrap_high":upper})
    pd.DataFrame(source_rows).to_csv(folder/"mechanism-comparisons.csv",index=False)
    case_rows=[];mask_rows=[]
    run=ROOT/"artifacts/runs"/ATTEMPT.name/"dual-evidence"/args.panel
    for protocol,name in source[["protocol","dataset"]].drop_duplicates().itertuples(index=False,name=None):
        entry=dataset(protocol,name)
        with np.load(project_path(entry["evaluation"]),allow_pickle=False) as f:
            y,types,train_types=f["test_y"],f["test_type"],f["train_type"]
            if "train_y" not in f:assert "reference-normal" in train_types
            train_y=f["train_y"] if "train_y" in f else (train_types!="reference-normal").astype(int)
        with np.load(run/protocol/name/"scores.npz",allow_pickle=False) as f:
            scores={k:f[k] for k in f.files}
        with np.load(run/protocol/name/"masks.npz",allow_pickle=False) as f:
            masks={k:f[k] for k in f.files}
        native=load_scores(protocol,name,"tabicl")
        for i,c in enumerate(load_cases(protocol,name)):
            covered=set(train_types[c["known_a"]])
            u=~np.isin(np.arange(len(train_types)),c["known_a"])
            state=np.where(train_y==0,"normal",np.where(np.isin(train_types,list(covered)),"covered","outside"))
            for mode,mm in masks.items():
                for kind in ["normal","covered","outside"]:
                    part=(state==kind)&u
                    mask_rows.append({"protocol":protocol,"dataset":name,"case":c["id"],"mask":mode,"kind":kind,
                        "available":int(part.sum()),"selected":int((part&mm[i]).sum()),
                        "selection_rate":float(mm[i,part].mean()) if part.any() else np.nan})
            for reference in ["native","zero-proxy","selected-zero","random-half"]:
                base=native[i] if reference=="native" else scores[reference][i]
                before=(rankdata(base)-.5)/len(base)
                after=(rankdata(scores["selected-half"][i])-.5)/len(base)
                # Rank-based swap diagnostics are descriptive; not an additive AP decomposition.
                anomaly_swap=np.where(y==1,after,before)
                normal_swap=np.where(y==0,after,before)
                threshold=np.quantile(before[y==0],.95)
                case_rows.append({"protocol":protocol,"dataset":name,"case":c["id"],"reference":reference,
                    "global_delta_ap":average_precision_score(y,after)-average_precision_score(y,before),
                    "only_anomalies_changed_delta_ap":average_precision_score(y,anomaly_swap)-average_precision_score(y,before),
                    "only_normals_changed_delta_ap":average_precision_score(y,normal_swap)-average_precision_score(y,before),
                    "normal_above_old_tail_before":float((before[y==0]>=threshold).mean()),
                    "normal_above_old_tail_after":float((after[y==0]>=threshold).mean())})
    pd.DataFrame(mask_rows).to_csv(folder/"mask-by-case.csv",index=False)
    pd.DataFrame(mask_rows).groupby(["protocol","dataset","mask","kind"],as_index=False)[["selection_rate"]].mean().to_csv(folder/"mask-by-source.csv",index=False)
    pd.DataFrame(case_rows).to_csv(folder/"rank-exchange-by-case.csv",index=False)
    bycase=pd.read_csv(folder/"by-case.csv")
    matrix=bycase.pivot(index=["protocol","dataset","case"],columns="method",values="global_ap")
    refs=["tabicl","tabicl-16","tabpfn3","tactic-noisy","random-half","selected-zero","zero-proxy"]
    a_stability=[]
    for ref in refs:
        delta=matrix["selected-half"]-matrix[ref]
        for (protocol,name),g in delta.groupby(level=["protocol","dataset"]):
            a_stability.append({"protocol":protocol,"dataset":name,"reference":ref,"case_wins":int((g>1e-9).sum()),
                "cases":len(g),"min_delta":g.min(),"max_delta":g.max(),"mean_delta":g.mean(),"std_delta":g.std()})
    pd.DataFrame(a_stability).to_csv(folder/"a-stability.csv",index=False)
    print(pd.DataFrame(source_rows).query("metric == 'global_ap'").to_string(index=False))
    print("MASK_ENRICHMENT")
    print(pd.DataFrame(mask_rows).groupby(["mask","kind"])["selection_rate"].mean().to_string())


if __name__=="__main__": main()
