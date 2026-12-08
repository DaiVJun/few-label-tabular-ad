"""Offline confirmation: every candidate score and every publicbaseline must be sealed before truth opens."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
from src.baselines.run import load_scores
from evaluation_metrics import anomaly_metrics
cfg=json.loads((A/"configs/vote-confirmation-sources.json").read_text());recipe=json.loads((A/"configs/selected-vote.json").read_text())
protocol=cfg["protocol"];run=ROOT/"artifacts/runs"/A.name/"pfn-vote/confirmation";baselines=["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy","rosas","extra-trees","lightgbm","isolation-forest","lof"]
regimes={r["case"]:r["regime"] for r in json.loads((A/"evidence/vote-confirmation-case-regimes.json").read_text())}
for item in cfg["sources"]:
 n=item["dataset"];receipt=json.loads((run/protocol/n/"receipt.json").read_text());cases=load_cases(protocol,n)
 assert receipt["recipe"]==recipe and receipt["case_ids"]==[c["id"] for c in cases] and receipt["known_a"]==[c["known_a"] for c in cases]
 for m in baselines:load_scores(protocol,n,m)
rows=[]
for item in cfg["sources"]:
 n=item["dataset"];cases=load_cases(protocol,n)
 with np.load(project_path(dataset(protocol,n)["evaluation"]),allow_pickle=False) as f:y,qt,ct=f["test_y"],f["test_type"],f["train_type"]
 with np.load(run/protocol/n/"scores.npz",allow_pickle=False) as f:v={k:f[k] for k in f.files}
 assert np.array_equal(v["primary"],v["risk-zero-plus-tc"])
 v.update({m:load_scores(protocol,n,m) for m in baselines})
 v["private-native-pair"]=.5*v["tabicl"].astype(float)+.5*v["native"].astype(float)
 for variant in ["risk-zero","risk-half"]:
  base=logit(np.clip(v["native"].astype(float),1e-7,1-1e-7));delta=logit(np.clip(v[variant].astype(float),1e-7,1-1e-7))-base
  shuffled=np.stack([d[np.random.default_rng(20261112+ci).permutation(len(d))] for ci,d in enumerate(delta)])
  v[variant+"-shuffled"]=expit(base+shuffled)
  v[variant+"-shuffled-plus-tc"]=.5*v["tabicl"].astype(float)+.5*v[variant+"-shuffled"]
 for m,matrix in v.items():
  for ci,c in enumerate(cases):
   score=matrix if matrix.ndim==1 else matrix[ci]
   rows.append({"protocol":protocol,"dataset":n,"case":c["id"],"regime":regimes[c["id"]],"method":m,**anomaly_metrics(y,score,qt,set(ct[c["known_a"]]))})
out=A/"results/pfn-vote/confirmation";out.mkdir(parents=True,exist_ok=True);d=pd.DataFrame(rows);d.to_csv(out/"by-case.csv",index=False)
metrics=["global_ap","covered_ap","outside_ap","auroc"];s=d.groupby(["dataset","method"],as_index=False)[metrics].mean();s.to_csv(out/"by-source.csv",index=False)
d.groupby(["dataset","regime","method"],as_index=False)[metrics].mean().to_csv(out/"by-source-regime.csv",index=False)
w=s.pivot(index="dataset",columns="method",values="global_ap");rng=np.random.default_rng(20261112);records=[]
for candidate in ["primary","risk-zero","primary-seed08"]:
 refs=[m for m in w if m!=candidate] if candidate=="primary" else (["tabicl","tabpfn3","native","random-zero","uniform-zero","risk-zero-shuffled"] if candidate=="risk-zero" else ["tc-seed08","pfn-seed08","native-pair-seed08"])
 for ref in refs:
  delta=(w[candidate]-w[ref]).to_numpy();samples=delta[rng.integers(len(delta),size=(20000,len(delta)))].mean(1);wins=int((delta>1e-9).sum());losses=int((delta<-1e-9).sum())
  records.append({"candidate":candidate,"reference":ref,"sources":len(delta),"wins":wins,"ties":len(delta)-wins-losses,"mean_delta_ap":delta.mean(),"median_delta_ap":np.median(delta),
   "source_bootstrap95_low":np.quantile(samples,.025),"source_bootstrap95_high":np.quantile(samples,.975),"one_sided_sign_p":binomtest(wins,wins+losses,.5,alternative="greater").pvalue if wins+losses else 1.})
pd.DataFrame(records).to_csv(out/"comparisons.csv",index=False)
z=d.pivot(index=["dataset","case"],columns="method",values="global_ap");stability=[]
for ref in ["tabicl","tabicl-16","tabpfn3","native-pair","random-zero-plus-tc"]:
 for n,g in z.groupby(level="dataset"):
  delta=g["primary"]-g[ref];stability.append({"dataset":n,"reference":ref,"a_cases":len(g),"wins":int((delta>1e-9).sum()),"mean_delta_ap":delta.mean(),"median_delta_ap":delta.median(),"min_delta_ap":delta.min(),"max_delta_ap":delta.max()})
pd.DataFrame(stability).to_csv(out/"a-stability.csv",index=False)
summary=pd.DataFrame(records)
show=baselines+["native-pair","risk-zero","random-zero-plus-tc","uniform-zero-plus-tc","row-remove-plus-tc","pseudo-positive-plus-tc","risk-zero-shuffled-plus-tc","pfn12"]
print(summary[(summary.candidate=="primary") & summary.reference.isin(show)].to_string(index=False))
print("SEED08",pd.DataFrame(records).query("candidate=='primary-seed08'").to_dict("records"))
print(w[["primary","tabicl","tabpfn3","native-pair","random-zero-plus-tc","row-remove-plus-tc","pseudo-positive-plus-tc","pfn12"]].round(6).to_string())
