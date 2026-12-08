"""Read only current receipts and public score identities; no evaluation truth."""
import json
from dual_score import ROOT,ATTEMPT
from src.baselines.run import load_scores
cfg=json.loads((ATTEMPT/"configs/dual-vote-confirmation.json").read_text());recipe=json.loads((ATTEMPT/cfg["recipe"]).read_text());p=cfg["protocol"];missing=[]
for s in cfg["sources"]:
 n=s["dataset"];row={"dataset":n}
 for name in ["confirmation","matched-controls"]:row[name]=(ROOT/"artifacts/runs"/ATTEMPT.name/"dual-vote"/name/p/n/"receipt.json").exists()
 absent=[]
 for method in recipe["confirmation"]["baseline_profiles"]:
  try:load_scores(p,n,method)
  except FileNotFoundError:absent.append(method)
 row["missing_baselines"]=absent;missing.extend((n,m) for m in absent);print(row)
print("MISSING_PUBLIC_BASELINES",len(missing))
