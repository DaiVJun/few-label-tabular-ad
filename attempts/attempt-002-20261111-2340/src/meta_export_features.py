"""Export historical-source score features without opening any evaluation truth."""
import json
import numpy as np
import dual_score as core
from meta_features import build,NAMES
config=json.loads((core.ATTEMPT/"configs/meta-stacking.json").read_text())
base=core.ROOT/"artifacts/runs"/core.ATTEMPT.name
from src.data.benchmark import dataset
rows=[]
for j,item in enumerate(config["sources"]):
    protocol,name,panel=item["protocol"],item["dataset"],item["panel"]
    out=core.ROOT/"artifacts/data/derived"/core.ATTEMPT.name/"meta-score-v1/features"/protocol/name
    public=core.run_dataset(protocol,name,["tabicl","tabpfn3","tactic-noisy"],cache_only=True)
    cases=core.load_cases(protocol,name);entry=dataset(protocol,name)
    if panel in ["state-confirmation","family-confirmation"]:
        statefile=base/"contrast-validation"/panel/protocol/name/"scores.npz";key="contrast-only"
    else:
        statefile=base/"contrast-state"/panel/protocol/name/"scores.npz";key="contrast-half"
    with np.load(statefile,allow_pickle=False) as f:state=f[key]
    native,pfn,teacher=[public[m] for m in ["tabicl","tabpfn3","tactic-noisy"]]
    assert native.shape==pfn.shape==state.shape==(len(cases),entry["query_rows"])
    values=np.stack([build(n,p,s,teacher,entry["context_rows"],entry["columns"]) for n,p,s in zip(native,pfn,state)])
    if j==0:
        order=np.random.default_rng(20261112).permutation(len(teacher))
        assert np.array_equal(values[0,order],build(native[0,order],pfn[0,order],state[0,order],teacher[order],entry["context_rows"],entry["columns"]))
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"features.npz",X=values,case_ids=np.asarray([c["id"] for c in cases]))
    (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"panel":panel,"cases":cases,"features":NAMES,
        "target_labels_per_case":20,"confirmed_normals":0,"evaluation_read":False,"historical_heads_loaded":False,
        "state_source":str(statefile.relative_to(core.ROOT)),"query_pool_used_for_ranks_and_statistics":True,
        "public_predictions_identity_checked":True},indent=2)+"\n")
    rows.append({"protocol":protocol,"dataset":name,"cases":len(cases),"query_rows":len(teacher),"matrix_shape":list(values.shape)})
(core.ATTEMPT/"evidence/meta-feature-export.json").write_text(json.dumps({"sources":len(rows),"cases":sum(r["cases"] for r in rows),
    "feature_count":len(NAMES),"features":NAMES,"prediction_truth_separation":True,"first_source_query_permutation_exact":True,"rows":rows},indent=2)+"\n")
print("EXPORTED_META_FEATURES",len(rows),sum(r["cases"] for r in rows),flush=True)
