"""Fresh first-A interface replay; record numerical effects for separate AP evaluation."""
import argparse,json,time
import numpy as np
import torch
from scipy.stats import spearmanr
from coverage_detector import PositiveReferenceDetector
from dual_score import ROOT,ATTEMPT,load_features,load_cases
from src.baselines.run import load_scores
parser=argparse.ArgumentParser();parser.add_argument("--available-only",action="store_true");args=parser.parse_args()
start=time.monotonic();model=PositiveReferenceDetector();loading=time.monotonic()-start
cfg=json.loads((ATTEMPT/"configs/coverage-confirmation-sources.json").read_text());rows=[]
for item in cfg["sources"]:
    name=item["dataset"];protocol=cfg["protocol"];sealed=ROOT/"artifacts/runs"/ATTEMPT.name/"coverage-score/confirmation"/protocol/name
    if args.available_only and not (sealed/"receipt.json").exists():continue
    assert (sealed/"receipt.json").exists(),name
    out=ROOT/"artifacts/runs"/ATTEMPT.name/"coverage-replay"/protocol/name
    if (out/"receipt.json").exists():rows.append(json.loads((out/"receipt.json").read_text()));continue
    x,q=load_features(protocol,name);case=load_cases(protocol,name)[0]
    torch.cuda.synchronize();start=time.monotonic()
    actual=model.detect(x,np.asarray(case["known_a"]),q);torch.cuda.synchronize();elapsed=time.monotonic()-start
    with np.load(sealed/"scores.npz",allow_pickle=False) as f:expected=f["held-point"][0]
    assert np.isfinite(actual).all() and actual.shape==expected.shape
    n,p=[load_scores(protocol,name,m)[0] for m in ["tabicl","tabpfn3"]]
    with np.load(sealed/"scores.npz",allow_pickle=False) as f:t=f["held-teacher"][0]
    perm=np.random.default_rng(20261112).permutation(len(q))
    reordered=model.combine(x,np.asarray(case["known_a"]),q[perm],n[perm],p[perm],t[perm])
    assert np.array_equal(reordered,expected[perm])
    out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"scores.npz",score=actual)
    row={"dataset":name,"case":case["id"],"seconds":elapsed,"context_rows":len(x),"query_rows":len(q),"columns":x.shape[1],
        "max_margin_difference":float(np.abs(actual-expected).max()),"changed_query_fraction":float((actual!=expected).mean()),
        "spearman":float(spearmanr(actual,expected).statistic),"combiner_query_permutation_exact":True,"target_updates":0,"evaluation_read":False}
    (out/"receipt.json").write_text(json.dumps(row,indent=2)+"\n");rows.append(row);print("META_INTERFACE",json.dumps(row),flush=True)
(ATTEMPT/"evidence/coverage-interface-runtime.json").write_text(json.dumps({"status":"complete" if len(rows)==10 else "partial-available",
 "sources":len(rows),"model_loading_seconds":loading,"no_shared_prediction_cache_in_detect":True,"native_calls":1,"pfn_calls":1,
 "tactic_calls":1,"state_calls":0,"target_updates":0,"evaluation_read":False,"ranking_score":"uncalibrated source-combiner margin",
 "numerical_policy":"record actual FP32 fresh inference differences; no rounding or arbitrary score-error acceptance guarantee; offline AP replay required","rows":rows},indent=2)+"\n")
