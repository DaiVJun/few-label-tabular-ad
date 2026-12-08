"""Separate offline evaluator; all prospective scores and supported baselines must be sealed."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
from src.baselines.run import load_scores
from evaluation_metrics import anomaly_metrics
parser=argparse.ArgumentParser();parser.add_argument("--core",action="store_true");args=parser.parse_args()
A=Path(__file__).resolve().parents[1];cfg=json.loads((A/"configs/coverage-confirmation-sources.json").read_text())
baselines=["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy","rosas","extra-trees","lightgbm","isolation-forest","lof"]
if args.core:baselines=baselines[:6]
run=ROOT/"artifacts/runs"/A.name/"coverage-score/confirmation";rows=[]
regimes={r["case"]:r["regime"] for r in json.loads((A/"evidence/coverage-confirmation-case-regimes.json").read_text())}
# Check completeness and identities before opening any truth.
for item in cfg["sources"]:
    protocol,name=cfg["protocol"],item["dataset"]
    assert (run/protocol/name/"receipt.json").exists(),name
    assert (run/protocol/name/"robustness-receipt.json").exists(),name
    for m in baselines:load_scores(protocol,name,m)
for item in cfg["sources"]:
    protocol,name=cfg["protocol"],item["dataset"];entry=dataset(protocol,name);path=run/protocol/name
    with np.load(project_path(entry["evaluation"]),allow_pickle=False) as f:y,typ,ct=f["test_y"],f["test_type"],f["train_type"]
    with np.load(path/"scores.npz",allow_pickle=False) as f:values={k:f[k] for k in f.files}
    with np.load(path/"robustness.npz",allow_pickle=False) as f:values.update({k:f[k] for k in f.files})
    values.update({m:load_scores(protocol,name,m) for m in baselines})
    for m,matrix in values.items():
        for i,c in enumerate(load_cases(protocol,name)):
            s=matrix if matrix.ndim==1 else matrix[i]
            rows.append({"protocol":protocol,"dataset":name,"case":c["id"],"regime":regimes[c["id"]],"method":m,
                **anomaly_metrics(y,s,typ,set(ct[c["known_a"]]))})
d=pd.DataFrame(rows);metrics=["global_ap","covered_ap","outside_ap","auroc"]
source=d.groupby(["dataset","method"],as_index=False)[metrics].mean()
out=A/("results/coverage-score/confirmation-core" if args.core else "results/coverage-score/confirmation");out.mkdir(parents=True,exist_ok=True)
d.to_csv(out/"by-case.csv",index=False);source.to_csv(out/"by-source.csv",index=False)
d.groupby(["dataset","regime","method"],as_index=False)[metrics].mean().to_csv(out/"by-source-regime.csv",index=False)
w=source.pivot(index="dataset",columns="method",values="global_ap");rng=np.random.default_rng(20261112)
refs={k:w[k] for k in w if k!="held-point"}
refs["stronger-native-envelope"]=w[["tabicl-16","tabpfn3"]].max(axis=1)
refs["strongest-expanded-envelope"]=w[baselines].max(axis=1)
records=[]
for r,s in refs.items():
    delta=w["held-point"]-s;values=delta.to_numpy()
    samples=values[rng.integers(len(values),size=(20000,len(values)))].mean(1)
    wins=int((values>1e-9).sum());losses=int((values<-1e-9).sum())
    records.append({"candidate":"held-point","reference":r,"sources":len(values),"wins":wins,
        "ties":len(values)-wins-losses,"mean_delta_ap":delta.mean(),"median_delta_ap":delta.median(),
        "source_bootstrap95_low":float(np.quantile(samples,.025)),"source_bootstrap95_high":float(np.quantile(samples,.975)),
        "one_sided_sign_p":binomtest(wins,wins+losses,.5,alternative="greater").pvalue if wins+losses else 1.})
pd.DataFrame(records).to_csv(out/"comparisons.csv",index=False)
stability=[]
for r in ["tabicl","tabicl-16","tabpfn3","native-pair","held-balanced"]:
    z=d.pivot(index=["dataset","case"],columns="method",values="global_ap")
    for name,g in z.groupby(level="dataset"):
        delta=g["held-point"]-g[r]
        stability.append({"dataset":name,"reference":r,"a_cases":len(delta),"wins":int((delta>1e-9).sum()),
            "ties":int((delta.abs()<=1e-9).sum()),"mean_delta_ap":delta.mean(),"median_delta_ap":delta.median(),
            "minimum_delta_ap":delta.min(),"maximum_delta_ap":delta.max()})
pd.DataFrame(stability).to_csv(out/"a-stability.csv",index=False)
print(pd.DataFrame(records).query("reference in @baselines or reference in ['native-pair','held-balanced','coverage-point','rank-three-held','task-selector','linear','no-ranks','no-logits','no-task-stats','source-seed13','source-seed14']").to_string(index=False))
print(w[["held-point","tabicl","tabicl-16","tabpfn3","tactic-noisy","native-pair","held-balanced"]].to_string())
print("FIXED_PRIMARY_UNSEEN_CONFIRMATION",len(w),"sources",len(d[d.method=="held-point"]),"20A tasks")
