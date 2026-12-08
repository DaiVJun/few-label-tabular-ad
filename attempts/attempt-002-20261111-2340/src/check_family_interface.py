"""Fresh standalone replay and latency on first prespecified A per confirmation source."""
import argparse,importlib.metadata,json,time
import numpy as np
import torch
from family_detector import FamilyStateDetector
from dual_score import ATTEMPT,ROOT,load_features,load_cases
parser=argparse.ArgumentParser();parser.add_argument('--available-only',action='store_true');args=parser.parse_args()
start=time.monotonic();model=FamilyStateDetector();loading=time.monotonic()-start
config=json.loads((ATTEMPT/"configs/protocol.json").read_text());rows=[]
for group in [g for panel in ["state-confirmation","family-confirmation"] for g in config["panels"][panel]]:
    for name in group["datasets"]:
        protocol=group["protocol"];panel="family-confirmation" if protocol=="family-confirmation-v1" else "state-confirmation";x,q=load_features(protocol,name);case=load_cases(protocol,name)[0]
        sealed=ROOT/"artifacts/runs"/ATTEMPT.name/"family-balance"/panel/protocol/name/"scores.npz"
        if args.available_only and not sealed.exists():continue
        assert sealed.exists(),str(sealed)
        out=ROOT/"artifacts/runs"/ATTEMPT.name/"family-replay"/protocol/name
        if (out/"receipt.json").exists():
            rows.append(json.loads((out/"receipt.json").read_text()));continue
        torch.cuda.synchronize();start=time.monotonic()
        score=model.detect(x,np.asarray(case["known_a"]),q)
        torch.cuda.synchronize();elapsed=time.monotonic()-start
        with np.load(sealed,allow_pickle=False) as f:expected=f["family-soft"][0]
        error=float(np.abs(score-expected).max())
        # Covertype branch diagnosis observed native/state exact and PFN max1.08e-5.
        # This FP32 guard is not an AP/ranking guarantee; evaluator measures replay effects.
        assert error<1e-4,error
        out=ROOT/"artifacts/runs"/ATTEMPT.name/"family-replay"/protocol/name;out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"scores.npz",score=score)
        row={"protocol":protocol,"dataset":name,"case":case["id"],"context_rows":len(x),"query_rows":len(q),"columns":x.shape[1],
             "seconds":elapsed,"max_score_error":error,"exact_score_parity":bool(np.array_equal(score,expected))}
        (out/"receipt.json").write_text(json.dumps(row,indent=2)+"\n")
        rows.append(row);print(json.dumps(row),flush=True)
receipt={"status":"complete" if len(rows)==13 else "partial-available-sources","sources":len(rows),"evaluation_read":False,"target_updates":0,"teacher_calls":0,"historical_heads_loaded":False,"new_parameters":0,"numerical_guard":1e-4,"exact_parity_not_required":True,
         "all_parameters_frozen":all(not p.requires_grad for p in model.native.parameters()),
         "new_u_token_parameter":hasattr(model.native.icl_predictor.y_encoder,"u_token"),
         "native_initial_loading_seconds":loading,"device":"RTX4090","timing_scope":"same process, fresh ordinary/state/PFN inference, first fixed A per source; no shared prediction cache, native initial loading separate",
         "packages":{k:importlib.metadata.version(k) for k in ["numpy","scipy","scikit-learn","torch","tabicl","tabpfn"]},"rows":rows}
assert not receipt["new_u_token_parameter"]
(ATTEMPT/"evidence/contrast-interface-runtime.json").write_text(json.dumps(receipt,indent=2)+"\n")
