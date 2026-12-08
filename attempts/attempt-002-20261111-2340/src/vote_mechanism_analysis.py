"""Offline explanation of the sealed TACTIC-vote confirmation and interface effects."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
from src.baselines.run import load_scores
cfg=json.loads((A/"configs/vote-confirmation-sources.json").read_text());p=cfg["protocol"];run=ROOT/"artifacts/runs"/A.name;rows=[];replay=[];runtime=[]
for item in cfg["sources"]:
 n=item["dataset"];cases=load_cases(p,n);path=run/"pfn-vote/confirmation"/p/n
 with np.load(project_path(dataset(p,n)["evaluation"]),allow_pickle=False) as f:cy,y,ct,qt=f["train_y"],f["test_y"],f["train_type"],f["test_type"]
 with np.load(path/"masks.npz",allow_pickle=False) as f:selected,random=f["selected"],f["random"]
 with np.load(path/"scores.npz",allow_pickle=False) as f:base,risk,rand=f["native"],f["risk-zero"],f["random-zero"];primary=f["primary"][0]
 for ci,c in enumerate(cases):
  known=set(ct[c["known_a"]]);u=~np.isin(np.arange(len(cy)),c["known_a"])
  cm={"normal":u&(cy==0),"covered":u&(cy==1)&np.isin(ct,list(known)),"outside":u&(cy==1)&~np.isin(ct,list(known))}
  qm={"normal":y==0,"covered":(y==1)&np.isin(qt,list(known)),"outside":(y==1)&~np.isin(qt,list(known))}
  clip=lambda z:logit(np.clip(z.astype(float),1e-7,1-1e-7))
  shift=clip(risk[ci])-clip(base[ci]);rshift=clip(rand[ci])-clip(base[ci])
  for g,m in cm.items():
   qmask=qm[g]
   rows.append({"dataset":n,"case":c["id"],"group":g,"unlabeled_context_rows":int(m.sum()),"query_rows":int(qmask.sum()),
    "risk_selected_rate":float(selected[ci,m].mean()) if m.any() else np.nan,"random_selected_rate":float(random[ci,m].mean()) if m.any() else np.nan,
    "ensemble_log_odds_shift":float(shift[qmask].mean()) if qmask.any() else np.nan,"random_log_odds_shift":float(rshift[qmask].mean()) if qmask.any() else np.nan})
 ip=run/"vote-interface"/p/n;receipt=json.loads((ip/"receipt.json").read_text());runtime.append(receipt)
 with np.load(ip/"scores.npz",allow_pickle=False) as f:fresh,perm,sub,take=f["fresh"],f["permuted_restored"],f["subset"],f["subset_indices"]
 replay.append({"dataset":n,"method":"primary","full_cached_ap":average_precision_score(y,primary),"fresh_ap":average_precision_score(y,fresh),
  "fresh_delta_ap":average_precision_score(y,fresh)-average_precision_score(y,primary),"query_permutation_delta_ap":average_precision_score(y,perm)-average_precision_score(y,fresh),
  "subset_positives":int(y[take].sum()),"subset_cached_ap":average_precision_score(y[take],primary[take]) if y[take].any() else np.nan,
  "subset_fresh_ap":average_precision_score(y[take],sub) if y[take].any() else np.nan})
 with np.load(run/"vote-native-subset"/p/n/"scores.npz",allow_pickle=False) as f:
  for m in ["tabicl","tabpfn3"]:
   expected=load_scores(p,n,m)[0,take]
   replay.append({"dataset":n,"method":m,"subset_positives":int(y[take].sum()),"subset_cached_ap":average_precision_score(y[take],expected) if y[take].any() else np.nan,
    "subset_fresh_ap":average_precision_score(y[take],f[m]) if y[take].any() else np.nan})
out=A/"results/pfn-vote/confirmation";d=pd.DataFrame(rows);d.to_csv(out/"teacher-query-diagnostics-by-case.csv",index=False)
summary=d.groupby(["dataset","group"],as_index=False)[["risk_selected_rate","random_selected_rate","ensemble_log_odds_shift","random_log_odds_shift"]].mean()
summary.to_csv(out/"teacher-query-diagnostics-by-source.csv",index=False)
pd.DataFrame(replay).to_csv(out/"interface-ap-replay.csv",index=False)
(A/"evidence/vote-interface-runtime.json").write_text(json.dumps({"sources":10,"rows":runtime,"checks":"fresh fullpool, samepool permutation, first32querysubset; use actual differences, no score rounding; subset behavior also tested on nativebranches",
 "query_subset_not_promised_equivalent":True,"evaluation_of_AP_in_separate_process":True},indent=2)+"\n")
print(summary[summary.dataset.isin(["climate-crashes","secom","synthetic-control","chess-rook-depth"])].round(6).to_string(index=False))
print("INTERFACE_AP",pd.DataFrame(replay).query("method=='primary'")[["dataset","fresh_delta_ap","query_permutation_delta_ap","subset_cached_ap","subset_fresh_ap"]].to_string(index=False))
