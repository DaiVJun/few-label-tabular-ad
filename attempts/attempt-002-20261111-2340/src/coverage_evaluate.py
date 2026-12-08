"""Offline evaluation of new coverage-development predictions; frozen-reference metrics reused."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,load_cases,project_path
from evaluation_metrics import anomaly_metrics
parser=argparse.ArgumentParser();parser.add_argument("--calibration",action="store_true");parser.add_argument("--calibration-ablations",action="store_true");parser.add_argument("--positive-background",action="store_true");args=parser.parse_args();args.calibration=args.calibration or args.calibration_ablations
study="positive-background-score" if args.positive_background else ("calibration-ablation-score" if args.calibration_ablations else ("calibration-score" if args.calibration else "coverage-score"))
cfg=json.loads((A/("configs/meta-positive-background.json" if args.positive_background else ("configs/meta-calibration-ablations.json" if args.calibration_ablations else ("configs/meta-calibration-training.json" if args.calibration else "configs/meta-coverage.json")))).read_text());rows=[]
for s in cfg["sources"]:
    protocol,name=s["protocol"],s["dataset"];entry=dataset(protocol,name)
    with np.load(project_path(entry["evaluation"]),allow_pickle=False) as f:y,typ,ct=f["test_y"],f["test_type"],f["train_type"]
    with np.load(ROOT/"artifacts/runs"/A.name/(study+"/cross-source")/protocol/name/"scores.npz",allow_pickle=False) as f:values={k:f[k] for k in f.files}
    with np.load(ROOT/"artifacts/data/derived"/A.name/"meta-coverage-v1/source-supervision"/protocol/name/"labels.npz",allow_pickle=False) as f:regimes=f["regimes"]
    for m,p in values.items():
        for ci,c in enumerate(load_cases(protocol,name)):
            rows.append({"protocol":protocol,"dataset":name,"case":c["id"],"regime":str(regimes[ci]),"method":m,
                **anomaly_metrics(y,p[ci],typ,set(ct[c["known_a"]]))})
d=pd.DataFrame(rows)
refs=pd.concat([pd.read_csv(A/"results/meta-score/cross-source/by-case.csv"),pd.read_csv(A/"results/meta-score/confirmation-core/by-case.csv")],ignore_index=True)
refs=refs[refs.method.isin(["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy","native-pair"])].copy()
conditions=d[d.method==cfg["variants"][0]][["protocol","dataset","case","regime"]]
refs=refs.drop(columns="regime",errors="ignore").merge(conditions,on=["protocol","dataset","case"],validate="many_to_one")
if args.calibration or args.positive_background:
    extra=pd.read_csv(A/"results/coverage-score/cross-source/by-case.csv")
    refs=pd.concat([refs,extra[extra.method.isin(["score-uniform","score-balanced","coverage-uniform","coverage-balanced","coverage-point"])]],ignore_index=True)
if args.calibration_ablations or args.positive_background:
    extra=pd.read_csv(A/"results/calibration-score/cross-source/by-case.csv")
    refs=pd.concat([refs,extra[extra.method.isin(["held-uniform","held-balanced","calibrated-uniform","calibrated-balanced","calibrated-point","calibrated-full"])]],ignore_index=True)
if args.positive_background:
    extra=pd.read_csv(A/"results/calibration-ablation-score/cross-source/by-case.csv")
    refs=pd.concat([refs,extra[extra.method.isin(["held-point","held-full"])]],ignore_index=True)
d=pd.concat([d,refs],ignore_index=True);metrics=["global_ap","covered_ap","outside_ap","auroc"]
out=A/("results/"+study+"/cross-source");out.mkdir(parents=True,exist_ok=True);d.to_csv(out/"by-case.csv",index=False)
src=d.groupby(["dataset","method"],as_index=False)[metrics].mean();src.to_csv(out/"by-source.csv",index=False)
cond=d.groupby(["dataset","regime","method"],as_index=False)[metrics].mean();cond.to_csv(out/"by-source-regime.csv",index=False)
w=src.pivot(index="dataset",columns="method",values="global_ap");records=[]
for m in cfg["variants"]:
    for ref in [k for k in ["tabicl","tabicl-16","tabpfn3","native-pair","score-uniform","score-balanced","coverage-uniform","coverage-balanced","coverage-point","held-uniform","held-balanced","calibrated-uniform","calibrated-balanced","held-point","held-full"] if k in w]:
        delta=w[m]-w[ref]
        records.append({"candidate":m,"reference":ref,"sources":len(delta),"wins":int((delta>1e-9).sum()),
            "ties":int((delta.abs()<=1e-9).sum()),"mean_delta_ap":delta.mean(),"median_delta_ap":delta.median()})
pd.DataFrame(records).to_csv(out/"comparisons.csv",index=False)
reg_rows=[]
for regime,g in cond.groupby("regime"):
    w=g.pivot(index="dataset",columns="method",values="global_ap")
    for m in cfg["variants"]:
        for ref in [k for k in ["tabicl","tabpfn3","native-pair","score-uniform","score-balanced","held-uniform","held-balanced"] if k in w]:
            delta=w[m]-w[ref]
            reg_rows.append({"regime":regime,"candidate":m,"reference":ref,"sources":len(delta),
                "wins":int((delta>1e-9).sum()),"mean_delta_ap":delta.mean(),"median_delta_ap":delta.median()})
pd.DataFrame(reg_rows).to_csv(out/"regime-comparisons.csv",index=False)
print(pd.DataFrame(records).query("reference in ['tabicl','tabpfn3','native-pair','score-uniform']").to_string(index=False))
print("DEVELOPMENT_ONLY",len(src.dataset.unique()),"sources; former10source confirmation now development")
