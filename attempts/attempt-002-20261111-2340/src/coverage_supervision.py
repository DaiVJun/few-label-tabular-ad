"""Explicit historical-source supervision export; separate from every feature scorer."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import dataset,project_path,load_cases
cfg=json.loads((A/"configs/meta-coverage.json").read_text());rows=[]
for item in cfg["sources"]:
    protocol,name=item["protocol"],item["dataset"];entry=dataset(protocol,name)
    with np.load(project_path(entry["evaluation"]),allow_pickle=False) as f:y,typ,ct=f["test_y"],f["test_type"],f["train_type"]
    positive=set(typ[y==1]);regimes=[];cases=load_cases(protocol,name)
    for c in cases:
        known=set(ct[c["known_a"]])
        regimes.append("binary" if len(positive)==1 else ("all-types" if positive<=known else ("single-type" if len(known)==1 else "partial-types")))
    out=ROOT/"artifacts/data/derived"/A.name/"meta-coverage-v1/source-supervision"/protocol/name
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"labels.npz",y=y,regimes=np.asarray(regimes),case_ids=np.asarray([c["id"] for c in cases]))
    rows.append({"protocol":protocol,"dataset":name,"unique_query_binary_labels":len(y),"query_positive_type_annotations":int(y.sum()),
        "given_A_context_type_annotations":len({k for c in cases for k in c["known_a"]}),"regime_counts":{k:regimes.count(k) for k in set(regimes)},
        "historical_role":"training supervision only; subtype annotations used only for historical sampling weights, never target scorer inputs"})
(A/"evidence/coverage-source-supervision.json").write_text(json.dumps({"sources":len(rows),"unique_query_binary_labels":sum(r["unique_query_binary_labels"] for r in rows),
 "query_positive_type_annotations":sum(r["query_positive_type_annotations"] for r in rows),
 "given_A_context_type_annotations":sum(r["given_A_context_type_annotations"] for r in rows),"rows":rows},indent=2)+"\n")
print("COVERAGE_HISTORICAL_SUPERVISION",len(rows),sum(r["unique_query_binary_labels"] for r in rows))
