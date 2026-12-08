"""Separate offline development evaluation for fixed-representation vote interventions."""
from pathlib import Path
import json,sys,argparse
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
from src.baselines.run import load_scores
from evaluation_metrics import anomaly_metrics
parser=argparse.ArgumentParser();parser.add_argument("--full",action="store_true");args=parser.parse_args()
study="development" if args.full else "pilot"
cfg=json.loads((A/("configs/pfn-vote-development.json" if args.full else "configs/pfn-vote-pilot.json")).read_text());rows=[]
recent={r["case"]:r["regime"] for r in json.loads((A/"evidence/coverage-confirmation-case-regimes.json").read_text())}
for s in cfg["sources"]:
 p,n=s["protocol"],s["dataset"];path=ROOT/"artifacts/runs"/A.name/"pfn-vote"/study/p/n
 assert (path/"receipt.json").exists(),n
 with np.load(project_path(dataset(p,n)["evaluation"]),allow_pickle=False) as f:y,qt,ct=f["test_y"],f["test_type"],f["train_type"]
 hist=ROOT/"artifacts/data/derived"/A.name/"meta-coverage-v1/source-supervision"/p/n/"labels.npz"
 if hist.exists():
  with np.load(hist,allow_pickle=False) as f:regimes=f["regimes"].copy();assert np.array_equal(f["case_ids"],[c["id"] for c in load_cases(p,n)])
 else:regimes=np.asarray([recent[c["id"]] for c in load_cases(p,n)])
 with np.load(path/"scores.npz",allow_pickle=False) as f:values={k:f[k] for k in f.files}
 values["tabicl"]=load_scores(p,n,"tabicl")[:cfg["max_a_cases"]];values["tabpfn3"]=load_scores(p,n,"tabpfn3")[:cfg["max_a_cases"]]
 values["native-pair"]=.5*values["tabicl"].astype(float)+.5*values["tabpfn3"].astype(float)
 if args.full:
  for m in ["tabicl-16","iclad-port-20a","deep-sad","tactic-noisy"]:
   b=load_scores(p,n,m);values[m]=np.broadcast_to(b,(len(values["native"]),len(qt))) if b.ndim==1 else b
  for variant in ["random-half","random-zero","uniform-half","uniform-zero"]:values[variant+"-plus-tc"]=.5*values["tabicl"].astype(float)+.5*values[variant].astype(float)
 for variant in ["risk-half","risk-zero"]:
  base=logit(np.clip(values["native"].astype(float),1e-7,1-1e-7))
  delta=logit(np.clip(values[variant].astype(float),1e-7,1-1e-7))-base
  shuffled=np.stack([d[np.random.default_rng(20261112+ci).permutation(len(d))] for ci,d in enumerate(delta)])
  values[variant+"-shuffled"]=expit(base+shuffled)
  values[variant+"-plus-tc"]=.5*values["tabicl"].astype(float)+.5*values[variant].astype(float)
 for m,v in values.items():
  for ci,c in enumerate(load_cases(p,n)[:cfg["max_a_cases"]]):
   known=set(ct[c["known_a"]]);regime=str(regimes[ci])
   rows.append({"protocol":p,"dataset":n,"case":c["id"],"regime":regime,"method":m,**anomaly_metrics(y,v[ci],qt,known)})
out=A/"results/pfn-vote"/study;out.mkdir(parents=True,exist_ok=True);d=pd.DataFrame(rows);d.to_csv(out/"by-case.csv",index=False)
metrics=["global_ap","covered_ap","outside_ap","auroc"]
d.groupby(["dataset","regime","method"],as_index=False)[metrics].mean().to_csv(out/"by-source-regime.csv",index=False)
s=d.groupby(["dataset","method"],as_index=False)[metrics].mean();s.to_csv(out/"by-source.csv",index=False);w=s.pivot(index="dataset",columns="method",values="global_ap");records=[]
for m in w:
 if m in ["tabicl","tabpfn3","native-pair","native","zero"]:continue
 for r in [x for x in ["tabicl","tabicl-16","tabpfn3","native-pair","native","random-half","random-zero","uniform-half","uniform-zero","random-half-plus-tc","random-zero-plus-tc","risk-half-shuffled","risk-zero-shuffled"] if x in w]:
  z=w[m]-w[r];records.append({"method":m,"reference":r,"sources":len(z),"wins":int((z>1e-9).sum()),"mean_delta_ap":z.mean(),"median_delta_ap":z.median()})
pd.DataFrame(records).to_csv(out/"comparisons.csv",index=False)
print(pd.DataFrame(records).query("method in ['risk-half','risk-zero','risk-half-plus-tc','risk-zero-plus-tc'] and reference in ['tabicl','tabpfn3','native-pair','random-half','random-zero','uniform-half','uniform-zero']").to_string(index=False))
