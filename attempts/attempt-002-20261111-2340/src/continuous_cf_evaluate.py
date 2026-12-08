"""Offline development evaluation, after all continuous-probe receipts are sealed."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
from src.baselines.run import load_scores
cfg=json.loads((A/"configs/continuous-cf-vote-pilot.json").read_text());run=ROOT/"artifacts/runs"/A.name/"continuous-cf-vote/pilot"
for item in cfg["sources"]:assert (run/item["protocol"]/item["dataset"]/"receipt.json").exists(),item
rows=[];numerical=[];teacher_diagnostics=[]
for item in cfg["sources"]:
 p,n=item["protocol"],item["dataset"];path=run/p/n;r=json.loads((path/"receipt.json").read_text());idx=np.asarray(r["case_indices"]);cases=load_cases(p,n)
 assert r["case_ids"]==[cases[i]["id"] for i in idx] and r["known_a"]==[cases[i]["known_a"] for i in idx]
 with np.load(project_path(dataset(p,n)["evaluation"]),allow_pickle=False) as f:y=f["test_y"];ct=f["train_type"];qt=f["test_type"];cy=f["train_y"] if "train_y" in f.files else (ct!="reference-normal").astype(int)
 with np.load(path/"scores.npz",allow_pickle=False) as f:values={k:f[k] for k in f.files}
 with np.load(path/"teacher.npz",allow_pickle=False) as f:raw=f["probability"]
 values.update({m:load_scores(p,n,m)[idx] for m in ["tabicl","tabicl-16","tabpfn3"]})
 values["native-pair"]=.5*values["tabicl"].astype(float)+.5*values["tabpfn3"].astype(float)
 values["private-native-pair"]=.5*values["tabicl"].astype(float)+.5*values["native"].astype(float)
 old=ROOT/"artifacts/runs"/A.name/"native-cf-vote/pilot"/p/n
 with np.load(old/"scores.npz",allow_pickle=False) as f:
  for k in ["tc-soft-plus-tc","tc-tactic-soft-plus-tc","dual-soft-plus-tc","tc-abstain-plus-tc","tc-positive-plus-tc"]:values["pilot-"+k]=f[k]
  binary=f["tc-soft"]
 with np.load(old/"risks.npz",allow_pickle=False) as f:mask={k:f[k].astype(bool) for k in f.files}
 numerical.append({"dataset":n,"zero_max_difference":float(np.abs(values["zero"]-values["native"]).max()),"top20_binary_replay_max_difference":float(np.abs(values["top20-soft"]-binary).max())})
 for ci,i in enumerate(idx):
  case=cases[i];known=np.asarray(case["known_a"]);covered=np.unique(ct[known]);assert (cy[known]==1).all() and (raw[ci,known]==0).all() and np.isfinite(raw[ci]).all()
  outside_q=(y==1)&~np.isin(qt,covered);inside_q=(y==1)&np.isin(qt,covered);u=np.ones(len(cy),dtype=bool);u[known]=False
  groups={"normal":u&(cy==0),"covered":u&(cy==1)&np.isin(ct,covered),"outside":u&(cy==1)&~np.isin(ct,covered)}
  for g,keep in groups.items():
   if not keep.any():continue
   teacher_diagnostics.append({"dataset":n,"case":case["id"],"group":g,"rows":int(keep.sum()),"marked_probability_mean":raw[ci,keep].mean(),
    "tc_top20_selection_rate":mask["tc"][ci,keep].mean(),"dual_top20_selection_rate":mask["dual"][ci,keep].mean(),"tc_tactic_top20_selection_rate":mask["tc-tactic"][ci,keep].mean()})
  for method,matrix in values.items():
   score=matrix[ci];metrics={"global":np.ones(len(y),dtype=bool),"covered":~outside_q,"outside":~inside_q}
   record={"protocol":p,"dataset":n,"case":case["id"],"method":method}
   for name,keep in metrics.items():record[name+"_ap"]=average_precision_score(y[keep],score[keep]) if y[keep].sum() and y[keep].sum()<keep.sum() else np.nan
   rows.append(record)
out=A/"results/continuous-cf-vote/pilot";out.mkdir(parents=True,exist_ok=True)
d=pd.DataFrame(rows);d.to_csv(out/"by-case.csv",index=False);s=d.groupby(["protocol","dataset","method"],as_index=False)[["global_ap","covered_ap","outside_ap"]].mean();s.to_csv(out/"by-source.csv",index=False)
w=s.pivot(index=["protocol","dataset"],columns="method",values="global_ap");records=[]
for group in ["ALL","vote-confirmation-v1","coverage-confirmation-v1","meta-confirmation-v1"]:
 z=w if group=="ALL" else w[w.index.get_level_values(0)==group]
 for m in w:
  if m in ["native","zero","tabicl","tabicl-16","tabpfn3","native-pair","private-native-pair"]:continue
  for ref in ["tabicl","tabicl-16","tabpfn3","native-pair","private-native-pair","uniform-continuous-plus-tc","permuted-continuous-plus-tc","random20-soft-plus-tc"]:
   delta=(z[m]-z[ref]).to_numpy();rng=np.random.default_rng(20261112);boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1);lo,hi=np.quantile(boot,[.025,.975])
   records.append({"group":group,"method":m,"reference":ref,"sources":len(delta),"wins":int((delta>1e-9).sum()),"mean_delta_ap":delta.mean(),"median_delta_ap":np.median(delta),"source_bootstrap_low":lo,"source_bootstrap_high":hi})
c=pd.DataFrame(records);c.to_csv(out/"comparisons.csv",index=False);pd.DataFrame(numerical).to_csv(out/"numerical-replay.csv",index=False)
td=pd.DataFrame(teacher_diagnostics);td.to_csv(out/"teacher-by-case.csv",index=False);td.groupby(["dataset","group"],as_index=False).mean(numeric_only=True).to_csv(out/"teacher-by-source.csv",index=False)
print(c[(c.group=="ALL") & c.method.str.endswith("-plus-tc") & c.reference.isin(["tabicl","tabpfn3","native-pair"])].round(6).to_string(index=False))
print("RECENT10",c[(c.group=="vote-confirmation-v1") & c.method.isin(["continuous-plus-tc","top10-soft-plus-tc","top20-soft-plus-tc","top30-soft-plus-tc"]) & c.reference.isin(["tabicl","tabpfn3","native-pair"])].round(6).to_string(index=False))
print("NUMERICAL",pd.DataFrame(numerical).max(numeric_only=True).to_dict())
