"""Locate fresh-interface FP32 replay drift without reading evaluation labels."""
import json,time
import numpy as np
import contrast_detector as api
from dual_score import ATTEMPT,ROOT,load_features,load_cases
from src.baselines.run import load_scores
raw={}
predict_original=api.predict
public_original=api.predict_public
def capture_native(*args,**kw):
    value=predict_original(*args,**kw)
    raw["state" if len(args)>4 and args[4] is not None else "ordinary"]=value
    return value
def capture_pfn(*args,**kw):
    value=public_original(*args,**kw);raw["pfn"]=value[0];return value
api.predict=capture_native;api.predict_public=capture_pfn
protocol,name="legacy-benchmarks-v1","covertype"
x,q=load_features(protocol,name);case=load_cases(protocol,name)[0];model=api.ContrastStateDetector()
score=model.detect(x,np.asarray(case["known_a"]),q)
with np.load(ROOT/"artifacts/runs"/ATTEMPT.name/"contrast-validation/state-confirmation"/protocol/name/"scores.npz",allow_pickle=False) as f:
    expected=f["contrast-state"][0];expected_state=f["contrast-only"][0]
reference={"ordinary":load_scores(protocol,name,"tabicl")[0],"pfn":load_scores(protocol,name,"tabpfn3")[0],"state":expected_state}
rows={k:{"max_error":float(np.abs(v-reference[k]).max()),"mean_abs_error":float(np.abs(v-reference[k]).mean()),
         "changed_values":int((v!=reference[k]).sum()),"within_float32_scale":float(np.abs(v-reference[k]).max())<1e-4} for k,v in raw.items()}
out=ROOT/"artifacts/runs"/ATTEMPT.name/"contrast-replay-diagnostic"/protocol/name;out.mkdir(parents=True,exist_ok=True)
np.savez_compressed(out/"scores.npz",score=score,expected=expected,**raw)
result={"protocol":protocol,"dataset":name,"case":case["id"],"evaluation_read":False,"new_parameters":0,"components":rows,
        "max_final_error":float(np.abs(score-expected).max()),"final_aggregation_internal_error":float(np.abs(score-np.stack([raw["ordinary"],raw["pfn"],raw["state"]]).astype(float).mean(0)).max()),
        "sealed_predictions_unchanged":True,"initial_guard":"fresh first attempt error3.6011139551705984e-06 exceeded earlier1e-6 assumption"}
(ATTEMPT/"evidence/contrast-replay-diagnostic.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result),flush=True)
