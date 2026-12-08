"""Source-level uncertainty, A-regime responses and numerical diagnostics; no model selection."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument("--confirmation",action="store_true");args=parser.parse_args();study="confirmation" if args.confirmation else "development"
out=A/"results/pfn-vote"/study;d=pd.read_csv(out/"by-case.csv");s=pd.read_csv(out/"by-source.csv")
w=s.pivot(index="dataset",columns="method",values="global_ap");primary="primary" if args.confirmation else "risk-zero-plus-tc";records=[];rng=np.random.default_rng(20261112)
for reference in ["tabicl","tabicl-16","tabpfn3","native-pair","random-zero-plus-tc","uniform-zero-plus-tc"]:
 if reference not in w:continue
 delta=(w[primary]-w[reference]).to_numpy();draw=delta[rng.integers(len(delta),size=(20000,len(delta)))].mean(1);wins=int((delta>1e-9).sum());losses=int((delta<-1e-9).sum())
 records.append({"candidate":primary,"reference":reference,"sources":len(delta),"wins":wins,"ties":len(delta)-wins-losses,"mean_delta_ap":delta.mean(),"median_delta_ap":np.median(delta),
  "source_bootstrap95_low":np.quantile(draw,.025),"source_bootstrap95_high":np.quantile(draw,.975),"one_sided_sign_p":binomtest(wins,wins+losses,.5,alternative="greater").pvalue if wins+losses else 1.})
pd.DataFrame(records).to_csv(out/"source-uncertainty.csv",index=False)
reg=d.groupby(["dataset","regime","method"],as_index=False)[["global_ap","covered_ap","outside_ap","auroc"]].mean();responses=[]
for regime,g in reg.groupby("regime"):
 z=g.pivot(index="dataset",columns="method",values="global_ap")
 for m,r in [(primary,"tabicl"),(primary,"tabpfn3"),(primary,"native-pair"),("risk-zero","native"),("risk-zero","random-zero")]:
  delta=z[m]-z[r];responses.append({"regime":regime,"candidate":m,"reference":r,"sources":len(delta),"wins":int((delta>1e-9).sum()),"mean_delta_ap":delta.mean(),"median_delta_ap":delta.median()})
pd.DataFrame(responses).to_csv(out/"a-condition-responses.csv",index=False)
cfg=json.loads((A/("configs/vote-confirmation-sources.json" if args.confirmation else "configs/pfn-vote-development.json")).read_text())
numerical=[];calls=0;allapos=True
for item in cfg["sources"]:
 p=cfg["protocol"] if args.confirmation else item["protocol"];n=item["dataset"];path=ROOT/"artifacts/runs"/A.name/"pfn-vote"/study/p/n
 receipt=json.loads((path/"receipt.json").read_text())
 for r in receipt["diagnostics"]:
  numerical.append({"dataset":n,"case":r["case"],"native_cache_max_difference":r["native_cache_max_difference"],"zero_intervention_max_difference":r["zero_intervention_max_difference"]})
  for mode,rows in r["decoder"].items():
   if mode=="pseudo-positive":continue
   calls+=len(rows);allapos=allapos and all(row["known_positive_logits_exact"] for row in rows)
pd.DataFrame(numerical).to_csv(out/"numerical-replay.csv",index=False)
q=s.pivot(index="dataset",columns="method",values="global_ap")
evidence={"source_count":len(w),"a_tasks":int((d.method==primary).sum()),"decoder_batches_with_positive_logits_checked":calls,"positive_class_logits_exact":allapos,
 "max_private_native_cache_probability_difference":max(r["native_cache_max_difference"] for r in numerical),
 "max_zero_intervention_probability_difference":max(r["zero_intervention_max_difference"] for r in numerical),
 "max_source_AP_difference_private_native_vs_public":float((q["native"]-q["tabpfn3"]).abs().max()),
 "independence":"bootstrap sources, A draws reuse queries and are not treated as independent datasets"}
(A/("evidence/vote-"+study+"-analysis.json")).write_text(json.dumps(evidence,indent=2)+"\n")
print("UNCERTAINTY",records);print("NUMERICAL",evidence)
