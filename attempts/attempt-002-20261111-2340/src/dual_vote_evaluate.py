"""Offline independent-source evaluation, after main, matched controls and11public references all seal."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
from src.baselines.run import load_scores
from evaluation_metrics import anomaly_metrics
cfg=json.loads((A/"configs/dual-vote-confirmation.json").read_text());recipe=json.loads((A/cfg["recipe"]).read_text());protocol=cfg["protocol"];run=ROOT/"artifacts/runs"/A.name/"dual-vote/confirmation";extra=ROOT/"artifacts/runs"/A.name/"dual-vote/matched-controls"
baselines=recipe["confirmation"]["baseline_profiles"]
regimes={r["case"]:r["regime"] for r in json.loads((A/"evidence/continuous-confirmation-case-regimes.json").read_text())}
# This loop must finish for every source before any evaluation_only path is opened.
for item in cfg["sources"]:
 n=item["dataset"];cases=load_cases(protocol,n)
 for base in [run,extra]:
  receipt=json.loads((base/protocol/n/"receipt.json").read_text())
  assert receipt["case_ids"]==[c["id"] for c in cases] and receipt["known_a"]==[c["known_a"] for c in cases]
  if base==run:assert receipt["recipe"]==recipe
  with np.load(base/protocol/n/"scores.npz",allow_pickle=False) as f:
   assert all(np.isfinite(f[k]).all() and f[k].shape==(len(cases),dataset(protocol,n)["query_rows"]) for k in f.files)
 for m in baselines:load_scores(protocol,n,m)
rows=[];mask_rows=[];numerical=[]
for item in cfg["sources"]:
 n=item["dataset"];cases=load_cases(protocol,n)
 with np.load(project_path(dataset(protocol,n)["evaluation"]),allow_pickle=False) as f:y,cy,ct,qt=f["test_y"],f["train_y"],f["train_type"],f["test_type"]
 with np.load(run/protocol/n/"scores.npz",allow_pickle=False) as f:v={k:f[k] for k in f.files}
 assert np.array_equal(v["primary"],v["primary-readout-plus-tc"])
 with np.load(extra/protocol/n/"scores.npz",allow_pickle=False) as f:
  for k in f.files:
   if k!="native":v[k]=f[k]
 for m in baselines:v[m]=load_scores(protocol,n,m)
 v["native-pair"]=.5*v["tabicl"].astype(float)+.5*v["tabpfn3"].astype(float)
 v["private-native-pair"]=.5*v["tabicl"].astype(float)+.5*v["native"].astype(float)
 numerical.append({"dataset":n,"zero_max_difference":float(np.abs(v["zero"]-v["native"]).max()),"public_private_PFN_max_difference":float(np.abs(v["tabpfn3"]-v["native"]).max())})
 with np.load(run/protocol/n/"masks.npz",allow_pickle=False) as f:masks={k:f[k].astype(bool) for k in f.files}
 with np.load(run/protocol/n/"conditional-teachers.npz",allow_pickle=False) as f:teacher=f["conditional07"]
 for ci,c in enumerate(cases):
  known=np.asarray(c["known_a"]);assert len(known)==len(np.unique(known))==20 and (cy[known]==1).all();covered=set(ct[known]);u=np.ones(len(cy),dtype=bool);u[known]=False
  groups={"normal":u&(cy==0),"covered":u&(cy==1)&np.isin(ct,list(covered)),"outside":u&(cy==1)&~np.isin(ct,list(covered))}
  for group,keep in groups.items():
   if not keep.any():continue
   mask_rows.append({"dataset":n,"case":c["id"],"regime":regimes[c["id"]],"group":group,"rows":int(keep.sum()),
    "conditional_selection_rate":masks["conditional"][ci,keep].mean(),"outlier_selection_rate":masks["outlier"][ci,keep].mean(),
    "outlier_only_selection_rate":(masks["outlier"][ci,keep]&~masks["conditional"][ci,keep]).mean(),
    "random_positive_selection_rate":masks["random-promotion"][ci,keep].mean(),"marked_probability_mean":teacher[ci,keep].mean()})
  for method,matrix in v.items():
   score=matrix if matrix.ndim==1 else matrix[ci]
   rows.append({"protocol":protocol,"dataset":n,"case":c["id"],"regime":regimes[c["id"]],"method":method,**anomaly_metrics(y,score,qt,covered)})
out=A/"results/dual-vote/confirmation";out.mkdir(parents=True,exist_ok=True);d=pd.DataFrame(rows);d.to_csv(out/"by-case.csv",index=False)
metrics=["global_ap","covered_ap","outside_ap","auroc"];s=d.groupby(["dataset","method"],as_index=False)[metrics].mean();s.to_csv(out/"by-source.csv",index=False)
d.groupby(["dataset","regime","method"],as_index=False)[metrics].mean().to_csv(out/"by-source-regime.csv",index=False)
w=s.pivot(index="dataset",columns="method",values="global_ap");w["strong-native-envelope"]=w[["tabicl","tabicl-16","tabpfn3"]].max(1);w["eleven-baseline-envelope"]=w[baselines].max(1)
records=[];rng=np.random.default_rng(20261112);boot_indices=rng.integers(len(w),size=(20000,len(w)))
sets={"primary":[m for m in w if m!="primary"],"primary-readout":["native","tc-only","tactic-only","conditional-abstain","soft-positive","swapped-roles","random-promotion","random-abstention","uniform-abstention","uniform-all-values","matched-random-positive","resubstitution","upstream-mixed-values"],
 "primary-seed08":["tc-seed08","pfn-seed08","native-pair-seed08"],"teacherfold09-plus-tc":["tabicl","tabicl-16","tabpfn3","native-pair","native-pair16views"]}
for candidate,refs in sets.items():
 for ref in refs:
  delta=(w[candidate]-w[ref]).to_numpy();samples=delta[boot_indices].mean(1);wins=int((delta>1e-9).sum());losses=int((delta<-1e-9).sum())
  records.append({"candidate":candidate,"reference":ref,"sources":len(w),"wins":wins,"ties":len(w)-wins-losses,"mean_delta_ap":delta.mean(),"median_delta_ap":np.median(delta),
   "source_bootstrap95_low":np.quantile(samples,.025),"source_bootstrap95_high":np.quantile(samples,.975),"one_sided_sign_p":binomtest(wins,wins+losses,.5,alternative="greater").pvalue if wins+losses else 1.})
r=pd.DataFrame(records);r.to_csv(out/"comparisons.csv",index=False)
pd.DataFrame(numerical).to_csv(out/"numerical-replay.csv",index=False);md=pd.DataFrame(mask_rows);md.to_csv(out/"teacher-by-case.csv",index=False);md.groupby(["dataset","group"],as_index=False).mean(numeric_only=True).to_csv(out/"teacher-by-source.csv",index=False)
z=d.pivot(index=["dataset","case"],columns="method",values="global_ap");a_rows=[]
for ref in ["tabicl","tabicl-16","tabpfn3","native-pair","native-pair16views","tc-only-plus-tc","random-abstention-plus-tc","matched-random-positive-plus-tc","uniform-all-values-plus-tc"]:
 for n,g in z.groupby(level="dataset"):
  delta=g["primary"]-g[ref];a_rows.append({"dataset":n,"reference":ref,"A_tasks":len(g),"wins":int((delta>1e-9).sum()),"mean_delta_ap":delta.mean(),"median_delta_ap":delta.median(),"minimum_delta_ap":delta.min(),"maximum_delta_ap":delta.max()})
pd.DataFrame(a_rows).to_csv(out/"a-stability.csv",index=False)
show=baselines+["native-pair","private-native-pair","native-pair16views","strong-native-envelope","eleven-baseline-envelope","tc-only-plus-tc","tactic-only-plus-tc","conditional-abstain-plus-tc","soft-positive-plus-tc","random-promotion-plus-tc","random-abstention-plus-tc","uniform-all-values-plus-tc","matched-random-positive-plus-tc","resubstitution-plus-tc","upstream-mixed-values-plus-tc"]
print(r[(r.candidate=="primary") & r.reference.isin(show)].round(6).to_string(index=False))
print("SEEDS",r[r.candidate.isin(["primary-seed08","teacherfold09-plus-tc"])].round(6).to_string(index=False))
print(w[["primary","tabicl","tabicl-16","tabpfn3","native-pair","native-pair16views","tc-only-plus-tc","resubstitution-plus-tc","upstream-mixed-values-plus-tc","uniform-all-values-plus-tc","matched-random-positive-plus-tc"]].round(6).to_string())
