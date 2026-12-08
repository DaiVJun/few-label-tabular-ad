"""Explicit historical supervision export; this is not a target scoring process."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path
A=Path(__file__).resolve().parents[1]
config=json.loads((A/"configs/meta-stacking.json").read_text());rows=[]
for item in config["sources"]:
    protocol,name=item["protocol"],item["dataset"]
    with np.load(project_path(dataset(protocol,name)["evaluation"]),allow_pickle=False) as f:y=f["test_y"]
    assert set(np.unique(y))=={0,1}
    out=ROOT/"artifacts/data/derived"/A.name/"meta-score-v1/source-supervision"/protocol/name;out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"labels.npz",y=y)
    rows.append({"protocol":protocol,"dataset":name,"historical_query_labels":len(y),"positives":int(y.sum())})
(A/"evidence/meta-source-supervision.json").write_text(json.dumps({"role":"all opened67 sources now historical supervised development; their query P/N labels train an extra combiner; they are not independent confirmation",
    "sources":len(rows),"unique_query_records_labeled":sum(r["historical_query_labels"] for r in rows),
    "target_task_policy":"future source excluded entirely from training; per target exactly given20A plusU and0N",
    "label_content":"historical query binary P/N only; context labels beyond given A are not combiner inputs","rows":rows},indent=2)+"\n")
print("EXPORTED_HISTORICAL_SUPERVISION",len(rows),sum(r["historical_query_labels"] for r in rows),flush=True)
