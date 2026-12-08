"""Verify standalone scoring against the sealed confirmation prediction, without truth."""
import importlib.metadata
import json
import time
import numpy as np
from foundation_detector import FoundationStateDetector
from dual_score import ATTEMPT,ROOT,load_features,load_cases

protocol,name="response-next-v1","wine-next"
x,q=load_features(protocol,name);case=load_cases(protocol,name)[0]
start=time.monotonic();model=FoundationStateDetector()
assert not hasattr(model.native.icl_predictor.y_encoder,"u_token")
score=model.detect(x,np.asarray(case["known_a"]),q)
with np.load(ROOT/"artifacts/runs"/ATTEMPT.name/"foundation-validation/foundation-confirmation"/protocol/name/"scores.npz",allow_pickle=False) as f:
    expected=f["foundation-state"][0]
error=float(np.abs(score-expected).max())
assert np.array_equal(score,expected),error
receipt={"protocol":protocol,"dataset":name,"case":case["id"],"max_score_error":error,
         "exact_frozen_score_parity":True,"historical_heads_loaded":False,"new_parameters":0,
         "target_updates":0,"evaluation_read":False,"seconds_with_initial_loading":time.monotonic()-start,
         "packages":{k:importlib.metadata.version(k) for k in ("numpy","scipy","scikit-learn","torch","tabicl","tabpfn")}}
(ATTEMPT/"evidence/foundation-interface.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt),flush=True)
