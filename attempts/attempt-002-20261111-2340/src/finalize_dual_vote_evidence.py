"""Summarize completed measurements, preserving development/confirmation separation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1]
dev=pd.read_csv(A/"results/mixed-vote/development/by-source.csv");cold=pd.read_csv(A/"results/dual-vote/confirmation/by-source.csv")
dev.loc[dev.method=="tc-positive-tactic-abstain-plus-tc","method"]="primary";dev["cohort"]="development97";cold["cohort"]="confirmation10";cold["protocol"]="continuous-confirmation-v1"
methods=["primary","tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy","native-pair"]
both=pd.concat([dev[dev.method.isin(methods)],cold[cold.method.isin(methods)]],ignore_index=True)
assert both.dataset.nunique()==107 and not (set(dev.dataset)&set(cold.dataset))
out=A/"results/dual-vote";out.mkdir(parents=True,exist_ok=True);both.to_csv(out/"all-source-observations.csv",index=False)
records=[]
for cohort in ["development97","confirmation10","all107-descriptive-only"]:
 d=both if cohort=="all107-descriptive-only" else both[both.cohort==cohort]
 w=d.pivot(index="dataset",columns="method",values="global_ap");w["strong-native-envelope"]=w[["tabicl","tabicl-16","tabpfn3"]].max(1);w["six-baseline-envelope"]=w[["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]].max(1)
 for ref in [m for m in w if m!="primary"]:
  delta=w.primary-w[ref];records.append({"cohort":cohort,"reference":ref,"sources":len(w),"wins":int((delta>1e-9).sum()),"ties":int((abs(delta)<=1e-9).sum()),"mean_delta_ap":delta.mean(),"median_delta_ap":delta.median()})
r=pd.DataFrame(records);r.to_csv(out/"cohort-comparisons.csv",index=False)
api=[json.loads(p.read_text()) for p in (ROOT/"artifacts/runs"/A.name/"dual-vote/api-confirmation").rglob("receipt.json")];assert len(api)==10
summary={"method":"dual-evidence-final-vote","primary_freeze_commit":"original-revision-omitted","status":"fixed method selected for majority-dataset objective, known losses retained",
 "development_sources":97,"development_tasks":873,"confirmation_sources":10,"confirmation_tasks":81,
 "inference_given_A":20,"inference_confirmed_N":0,"target_parameter_updates":0,"source_parameter_training_required":0,
 "API_replays":len(api),"API_score_max_difference":max(x["cache_max_difference"] for x in api),"API_query_permutation_max_difference":max(x["query_permutation_max_difference"] for x in api),
 "fresh_detect_seconds":{"min":min(x["primary_fresh_seconds"] for x in api),"median":float(np.median([x["primary_fresh_seconds"] for x in api])),"max":max(x["primary_fresh_seconds"] for x in api)},
 "cohort_observations":records,"independent_limitations":["ordinary/nativepair mean AP delta is negative on ten-source confirmation despite6of10wins","Polish bankruptcy major loss; no source-specific rule or post-result primary change","the ten-source cohort has8binary sources, Parkinson recording-strata and robot action-type proxies","pretraining-source exclusion not independently established; independence means held out from this attempt97-source design"],
 "evidence":"results/dual-vote/confirmation/comparisons.csv"}
(A/"evidence/final-method-evidence.json").write_text(json.dumps(summary,indent=2)+"\n")
print(r[r.reference.isin(["tabicl","tabicl-16","tabpfn3","native-pair","strong-native-envelope","six-baseline-envelope"])].round(6).to_string(index=False))
print("API",summary["API_score_max_difference"],summary["API_query_permutation_max_difference"],summary["fresh_detect_seconds"])
