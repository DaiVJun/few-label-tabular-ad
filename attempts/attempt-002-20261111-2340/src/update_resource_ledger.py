"""Summarize actual own receipts and fit logs without treating wall sums as GPU-active time."""
from pathlib import Path
import json
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];run=ROOT/"artifacts/runs"/A.name
stages={}
for p in run.rglob("receipt.json"):
 try:r=json.loads(p.read_text())
 except (ValueError,OSError):continue
 key=p.relative_to(run).parts[0];v=stages.setdefault(key,{"sealed_bundles":0,"stage_receipt_seconds":0.})
 v["sealed_bundles"]+=1;v["stage_receipt_seconds"]+=float(r.get("seconds",0))
fits={}
for p in (A/"evidence").glob("*fit-ledger.json"):
 r=json.loads(p.read_text());rows=r.get("fits",[])
 if isinstance(rows,list):fits[p.name]={"recorded_fits":len(rows),"seconds":sum(float(x.get("seconds",0)) for x in rows),"engineering_reproduction_fits":sum(x.get("variant")=="source-reproduction" for x in rows)}
result={"updated_utc":datetime.now(timezone.utc).isoformat(),"status":"completed majority-dataset method selection; known source losses retained",
 "measurement":"sealed own receipt wall-time sums include CPU baseline fills and overlap; these are not GPU-active times or calendar elapsed time; unsealed engineering calls excluded",
 "candidate_backbone_parameter_updates":0,"candidate_target_parameter_updates":0,
 "source_parameter_fits":"nonzero GBDT/logistic/RF fits, cross-source folds and final source fits separately listed",
 "public_baselines":"supported full profiles; DeepSAD/ROSAS perform actual neural fits, so no zero-total-neural-fit claim",
 "source_fit_ledgers":fits,"stages":stages}
(A/"evidence/resource-ledger.json").write_text(json.dumps(result,indent=2)+"\n")
models=[]
model_manifest=json.loads((A/"configs/retained-models.json").read_text());old=model_manifest["models"]
for r in old:
 if Path(r["path"]).suffix==".pt" and (ROOT/r["path"]).exists():models.append(r)
for p in sorted((ROOT/"artifacts/models"/A.name).rglob("*")):
 if p.suffix not in [".txt",".joblib"] or not p.is_file():continue
 models.append({"method":p.parent.name+"/"+p.stem,"path":str(p.relative_to(ROOT)),"bytes":p.stat().st_size,
  "purpose":"latest final source endpoint for the recorded negative-method/mechanism or matched robustness replay; no fold checkpoints"})
model_manifest["models"]=models
(A/"configs/retained-models.json").write_text(json.dumps(model_manifest,indent=2)+"\n")
print("RESOURCE_LEDGER",len(stages),"stages",sum(x["recorded_fits"] for x in fits.values()),"source fits",len(models),"retained final endpoints")
