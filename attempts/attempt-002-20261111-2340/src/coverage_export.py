"""Export source-development coverage features without reading evaluation truth."""
from pathlib import Path
import json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[3];A=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.data.benchmark import deny_truth,load_features,load_cases
from src.baselines.run import load_scores
from meta_features import build as score_features,NAMES as SCORE_NAMES
from coverage_features import build,POINT,GLOBAL
sys.addaudithook(deny_truth)
cfg=json.loads((A/"configs/meta-coverage.json").read_text());ix=[i for i,n in enumerate(SCORE_NAMES) if "state" not in n];rows=[]
for si,item in enumerate(cfg["sources"]):
    protocol,name=item["protocol"],item["dataset"];x,q=load_features(protocol,name);cases=load_cases(protocol,name)
    out=ROOT/"artifacts/data/derived"/A.name/"meta-coverage-v1/features"/protocol/name
    if (out/"receipt.json").exists():continue
    start=time.monotonic();n,p,t=[load_scores(protocol,name,m) for m in ["tabicl","tabpfn3","tactic-noisy"]];values=[]
    for ci,c in enumerate(cases):
        base=score_features(n[ci],p[ci],n[ci],t,len(x),x.shape[1])[:,ix];geo=build(x,np.asarray(c["known_a"]),q)
        if si==0 and ci==0:
            order=np.random.default_rng(20261112).permutation(len(x));inverse=np.argsort(order)
            other=build(x[order],inverse[np.asarray(c["known_a"])],q)
            assert np.allclose(geo,other,atol=1e-6,rtol=0)
            perm=np.random.default_rng(20261112).permutation(len(q))
            assert np.allclose(geo[perm],build(x,np.asarray(c["known_a"]),q[perm]),atol=1e-6,rtol=0)
        values.append(np.column_stack([base,geo]))
    out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"features.npz",X=np.stack(values),case_ids=np.asarray([c["id"] for c in cases]))
    row={"protocol":protocol,"dataset":name,"shape":list(np.stack(values).shape),"evaluation_read":False,"target_labels":20,
        "confirmed_normals":0,"feature_names":[SCORE_NAMES[i] for i in ix]+POINT+GLOBAL,"seconds":time.monotonic()-start}
    (out/"receipt.json").write_text(json.dumps(row,indent=2)+"\n");rows.append(row)
    print("COVERAGE_FEATURES",name,round(time.monotonic()-start,2),flush=True)
(A/"evidence/coverage-feature-export.json").write_text(json.dumps({"evaluation_read":False,"source_count":len(cfg["sources"]),"rows":rows},indent=2)+"\n")
