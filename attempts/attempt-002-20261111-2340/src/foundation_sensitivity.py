"""Native-state local sensitivity; fixed main settings are not reselected."""
import json,time
import numpy as np
import torch
import dual_score as core
from gate_score import a_percentile
from ensemble import rank_mean

torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
config=json.loads((core.ATTEMPT/"configs/protocol.json").read_text())
settings=json.loads((core.ATTEMPT/"configs/foundation-sensitivity.json").read_text())["settings"]
model=core.load_model("native-state");base=core.ROOT/"artifacts/runs"/core.ATTEMPT.name
for group in config["panels"]["foundation-confirmation"]:
    protocol=group["protocol"]
    for name in group["datasets"]:
        out=base/"foundation-sensitivity/foundation-confirmation"/protocol/name
        if (out/"receipt.json").exists():continue
        start=time.monotonic();x,q=core.load_features(protocol,name);cases=core.load_cases(protocol,name)
        baseline=core.run_dataset(protocol,name,["tabicl","tabpfn3"],cache_only=True)
        teacher,fold=core.teacher_scores(x,base/"foundation-validation/foundation-confirmation/teachers"/protocol/(name+".npz"))
        values={k:[] for k in list(settings)+["reliable-"+k for k in settings]}
        for i,case in enumerate(cases):
            known=case["known_a"];native,pfn=baseline["tabicl"][i],baseline["tabpfn3"][i]
            active=a_percentile(known,teacher,fold)>.5;proxy=rank_mean(native,pfn,native)
            for key,(fraction,strength) in settings.items():
                selection=core.masks(known,teacher,fold,fraction)["selected"]
                state=core.predict(model,x,q,known,selection,strength)
                score=rank_mean(native,pfn,state)
                values[key].append(score);values["reliable-"+key].append(score if active else proxy)
        values={k:np.stack(v) for k,v in values.items()}
        with np.load(base/"foundation-validation/foundation-confirmation"/protocol/name/"scores.npz",allow_pickle=False) as f:
            values["foundation-state"]=f["foundation-state"]
        with np.load(base/"reliability-gate/foundation-confirmation"/protocol/name/"scores.npz",allow_pickle=False) as f:
            values["reliable-foundation-state"]=f["reliable-foundation-state"]
        assert all(v.shape==(len(cases),len(q)) and np.isfinite(v).all() for v in values.values())
        out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"scores.npz",**values)
        receipt={"protocol":protocol,"dataset":name,"cases":cases,"settings":settings,"seconds":time.monotonic()-start,
                 "evaluation_read":False,"target_updates":0,"fixed_main_unchanged":True}
        (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
        print("NATIVE_SENSITIVITY",name,round(receipt["seconds"],2),flush=True)
