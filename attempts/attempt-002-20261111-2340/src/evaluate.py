"""Offline evaluator. Never imported by the prediction program."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.data.benchmark import dataset, manifest, load_cases, project_path
from src.baselines.run import load_scores
from evaluation_metrics import anomaly_metrics

ATTEMPT = Path(__file__).resolve().parents[1]
METRICS = ["global_ap", "covered_ap", "outside_ap", "auroc"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel",required=True)
    parser.add_argument("--run",default="fixed-fusion")
    args=parser.parse_args()
    config=json.loads((ATTEMPT/"configs/protocol.json").read_text())
    run=ROOT/"artifacts/runs"/ATTEMPT.name/args.run/args.panel
    rows=[]
    for group in config["panels"][args.panel]:
        protocol=group["protocol"]
        for name in group["datasets"] or manifest(protocol)["datasets"]:
            entry=dataset(protocol,name)
            with np.load(project_path(entry["evaluation"]),allow_pickle=False) as f:
                y,kinds=f["test_y"],f["test_type"]
                train_type=f["train_type"] if "train_type" in f else None
            with np.load(run/protocol/name/"scores.npz",allow_pickle=False) as f:
                scores={k:f[k] for k in f.files}
            budget=run/protocol/name/"native-budget.npz"
            if budget.exists():
                with np.load(budget,allow_pickle=False) as f:
                    scores["native-direct24"]=scores["native-24"]
                    scores["native-24"]=f["native-24"]
            scores.update({m:load_scores(protocol,name,m) for m in config["baselines"]})
            for m, matrix in scores.items():
                for i,case in enumerate(load_cases(protocol,name)):
                    score=matrix if matrix.ndim==1 else matrix[i]
                    covered=set(train_type[case["known_a"]]) if train_type is not None else set()
                    measures=anomaly_metrics(y,score,kinds,covered)
                    if train_type is None: measures["covered_ap"]=measures["outside_ap"]=np.nan
                    rows.append({"protocol":protocol,"dataset":name,"case":case["id"],"method":m,**measures})
    frame=pd.DataFrame(rows)
    assert not frame.duplicated(["protocol","dataset","case","method"]).any()
    source=frame.groupby(["protocol","dataset","method"],as_index=False)[METRICS].mean()
    output=ATTEMPT/"results"/args.run/args.panel
    output.mkdir(parents=True,exist_ok=True)
    frame.to_csv(output/"by-case.csv",index=False)
    source.to_csv(output/"by-source.csv",index=False)
    matrix=source.pivot(index=["protocol","dataset"],columns="method",values="global_ap")
    comparators={m:matrix[m] for m in config["baselines"]}
    comparators["stronger-native"]=matrix[["tabicl-16","tabpfn3"]].max(axis=1)
    comparators["strongest-five"]=matrix[["tabicl","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]].max(axis=1)
    if "native-24" in matrix:
        comparators["native-24"]=matrix["native-24"]
        comparators["stronger-native-24"]=matrix[["native-24","tabpfn3"]].max(axis=1)
    comparisons=[]
    for candidate in config.get("studies",{}).get(args.run,{}).get("candidates",config["candidates"]):
        for reference, value in comparators.items():
            delta=matrix[candidate]-value
            comparisons.append({"candidate":candidate,"reference":reference,"datasets":len(delta),
                                "wins":int((delta>1e-9).sum()),"ties":int((delta.abs()<=1e-9).sum()),
                                "mean_delta_ap":delta.mean(),"median_delta_ap":delta.median()})
    comparison=pd.DataFrame(comparisons)
    comparison.to_csv(output/"comparisons.csv",index=False)
    print(matrix.round(5).to_string())
    print(comparison.to_string(index=False))


if __name__=="__main__":
    main()
