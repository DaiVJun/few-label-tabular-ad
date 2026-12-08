"""Component timings on the first prespecified A of each confirmation source, no truth."""
import json,time
import numpy as np
import torch
from foundation_detector import FoundationStateDetector
from dual_score import ATTEMPT,ROOT,load_features,load_cases,teacher_scores,masks,predict
from src.baselines.run import predict as predict_public,load_scores
from ensemble import rank_mean

def timed(function):
    torch.cuda.synchronize();start=time.monotonic();result=function();torch.cuda.synchronize()
    return result,time.monotonic()-start

start=time.monotonic();model=FoundationStateDetector();loading=time.monotonic()-start
config=json.loads((ATTEMPT/"configs/protocol.json").read_text());rows=[]
for group in config["panels"]["foundation-confirmation"]:
    protocol=group["protocol"]
    for name in group["datasets"]:
        x,q=load_features(protocol,name);case=load_cases(protocol,name)[0];known=np.asarray(case["known_a"])
        (teacher,fold),teacher_time=timed(lambda:teacher_scores(x))
        selection=masks(known,teacher,fold)["selected"]
        native,native_time=timed(lambda:predict(model.native,x,q,known))
        state,state_time=timed(lambda:predict(model.native,x,q,known,selection,.5))
        pfn,pfn_time=timed(lambda:predict_public(x,q,[{"known_a":known.tolist()}],model.pfn_profile,"cuda")[0])
        score=rank_mean(native,pfn,state)
        with np.load(ROOT/"artifacts/runs"/ATTEMPT.name/"foundation-validation/foundation-confirmation"/protocol/name/"scores.npz",allow_pickle=False) as f:
            expected=f["foundation-state"][0]
        with np.load(ROOT/"artifacts/runs"/ATTEMPT.name/"foundation-validation/foundation-confirmation"/protocol/name/"scores.npz",allow_pickle=False) as f:
            sealed_state=f["native-half"][0]
        with np.load(ROOT/"artifacts/runs"/ATTEMPT.name/"foundation-validation/foundation-confirmation"/protocol/name/"masks.npz",allow_pickle=False) as f:
            mask_parity=bool(np.array_equal(selection,f["selected"][0]))
        component_errors={"ordinary":float(np.abs(native-load_scores(protocol,name,"tabicl")[0]).max()),
                          "state":float(np.abs(state-sealed_state).max()),
                          "pfn":float(np.abs(pfn-load_scores(protocol,name,"tabpfn3")[0]).max())}
        replay=ROOT/"artifacts/runs"/ATTEMPT.name/"numerical-replay"/protocol/name
        replay.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(replay/"scores.npz",score=score,native=native,state=state,pfn=pfn)
        assert mask_parity and max(component_errors.values())<1e-6,component_errors
        row={"protocol":protocol,"dataset":name,"case":case["id"],"context_rows":len(x),"query_rows":len(q),"columns":x.shape[1],
             "teacher_seconds":teacher_time,"ordinary_seconds":native_time,"state_seconds":state_time,"pfn_seconds":pfn_time,
             "total_seconds":teacher_time+native_time+state_time+pfn_time,
             "mask_parity":mask_parity,"component_max_errors":component_errors,"changed_query_scores":int((score!=expected).sum()),"max_score_error":float(np.abs(score-expected).max()),"exact_score_parity":bool(np.array_equal(score,expected))}
        rows.append(row);print(json.dumps(row),flush=True)

receipt={"native_initial_loading_seconds":loading,"gpu":"RTX 4090","protocol":"first fixed A per source; initial native loading separate; includes each query batch and fresh twofold teacher; warm process, no shared score cache",
         "evaluation_read":False,"target_updates":0,"all_parameters_frozen":all(not p.requires_grad for p in model.native.parameters()),"rows":rows}
(ATTEMPT/"evidence/foundation-runtime.json").write_text(json.dumps(receipt,indent=2)+"\n")
