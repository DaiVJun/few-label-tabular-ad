"""Offline full873A development; never interprets the97 opened sources as independent confirmation."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
from src.baselines.run import load_scores
from evaluation_metrics import anomaly_metrics
cfg=json.loads((A/"configs/mixed-vote-full-development.json").read_text());run=ROOT/"artifacts/runs"/A.name/"mixed-vote/development"
baselines=["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]
for item in cfg["sources"]:
 assert (run/item["protocol"]/item["dataset"]/"receipt.json").exists(),item
 for method in baselines:load_scores(item["protocol"],item["dataset"],method)
rows=[];numerical=[]
for item in cfg["sources"]:
 p,n=item["protocol"],item["dataset"];path=run/p/n;r=json.loads((path/"receipt.json").read_text());idx=np.asarray(r["case_indices"]);cases=load_cases(p,n)
 assert r["case_ids"]==[cases[i]["id"] for i in idx] and r["known_a"]==[cases[i]["known_a"] for i in idx]
 with np.load(project_path(dataset(p,n)["evaluation"]),allow_pickle=False) as f:y,ct,qt=f["test_y"],f["train_type"],f["test_type"]
 with np.load(path/"scores.npz",allow_pickle=False) as f:v={k:f[k] for k in f.files}
 for m in baselines:
  score=load_scores(p,n,m);v[m]=np.broadcast_to(score,(len(idx),len(score))) if score.ndim==1 else score[idx]
 v["native-pair"]=.5*v["tabicl"].astype(float)+.5*v["tabpfn3"].astype(float)
 v["private-native-pair"]=.5*v["tabicl"].astype(float)+.5*v["native"].astype(float)
 previous=ROOT/"artifacts/runs"/A.name/"continuous-cf-vote/pilot"/p/n
 with np.load(previous/"scores.npz",allow_pickle=False) as f:old=f["top20-soft"]
 old_indices=json.loads((previous/"receipt.json").read_text())["case_indices"]
 numerical.append({"dataset":n,"zero_max_difference":float(np.abs(v["zero"]-v["native"]).max()),"tc_soft_implementation_replay_max_difference":float(np.abs(v["tc-soft"][old_indices]-old).max())})
 for ci,i in enumerate(idx):
  c=cases[i];covered=set(ct[c["known_a"]])
  for method,matrix in v.items():
   score=matrix[ci];rows.append({"protocol":p,"dataset":n,"case":c["id"],"method":method,**anomaly_metrics(y,score,qt,covered)})
out=A/"results/mixed-vote/development";out.mkdir(parents=True,exist_ok=True)
d=pd.DataFrame(rows);d.to_csv(out/"by-case.csv",index=False);s=d.groupby(["protocol","dataset","method"],as_index=False)[["global_ap","covered_ap","outside_ap","auroc"]].mean();s.to_csv(out/"by-source.csv",index=False)
w=s.pivot(index=["protocol","dataset"],columns="method",values="global_ap")
w["strong-native-envelope"]=w[["tabicl","tabicl-16","tabpfn3"]].max(axis=1);w["six-baseline-envelope"]=w[baselines].max(axis=1)
records=[]
for group in ["ALL","vote-confirmation-v1","coverage-confirmation-v1","meta-confirmation-v1"]:
 z=w if group=="ALL" else w[w.index.get_level_values(0)==group]
 for m in [v for v in w if v.endswith("-plus-tc")]:
  for ref in ["tabicl","tabicl-16","tabpfn3","native-pair","private-native-pair","tc-soft-plus-tc","tc-tactic-rank-soft-plus-tc","tc-positive-random-abstain-plus-tc","strong-native-envelope","six-baseline-envelope"]:
   delta=(z[m]-z[ref]).dropna().to_numpy()
   if not len(delta):continue
   rng=np.random.default_rng(20261112);b=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1);lo,hi=np.quantile(b,[.025,.975])
   records.append({"group":group,"method":m,"reference":ref,"sources":len(delta),"wins":int((delta>1e-9).sum()),"ties":int((np.abs(delta)<=1e-9).sum()),"mean_delta_ap":delta.mean(),"median_delta_ap":np.median(delta),"source_bootstrap_low":lo,"source_bootstrap_high":hi})
r=pd.DataFrame(records);r.to_csv(out/"comparisons.csv",index=False);pd.DataFrame(numerical).to_csv(out/"numerical-replay.csv",index=False)
print(r[(r.group=="ALL") & r.reference.isin(["tabicl","tabpfn3","native-pair","strong-native-envelope","six-baseline-envelope"])].round(6).to_string(index=False))
print("RECENT10",r[(r.group=="vote-confirmation-v1") & r.method.isin(["tc-soft-tactic-abstain-plus-tc","tc-positive-tactic-abstain-plus-tc","tc-tactic-rank-soft-plus-tc","tc-soft-plus-tc"]) & r.reference.isin(["tabicl","tabpfn3","native-pair","strong-native-envelope"])].round(6).to_string(index=False))
print("LOCATION",r[(r.group=="ALL") & (r.method=="upstream-and-readout-soft-plus-tc")].round(6).to_string(index=False))
print("NUMERICAL",pd.DataFrame(numerical).max(numeric_only=True).to_dict())
