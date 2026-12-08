"""Match soft-state vector norms while retaining the original label direction."""
import argparse,json,time
import numpy as np
import torch
import dual_score as core
from ensemble import rank_mean

parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=[0,1],required=True);args=parser.parse_args()
config=json.loads((core.ATTEMPT/"configs/protocol.json").read_text())
panels=["development","confirmation","second-confirmation","fresh","foundation-confirmation","foundation-extension","stress"]
tasks=[(p,g["protocol"],n) for p in panels for g in config["panels"][p] for n in (g["datasets"] or core.manifest(g["protocol"])["datasets"])]
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
model=core.load_model("native-state");base=core.ROOT/"artifacts/runs"/core.ATTEMPT.name/"norm-control"
for panel,protocol,name in tasks[args.shard::2]:
    out=base/panel/protocol/name
    if (out/"receipt.json").exists():continue
    start=time.monotonic();x,q=core.load_features(protocol,name);cases=core.load_cases(protocol,name)
    baseline=core.run_dataset(protocol,name,["tabicl","tabpfn3"],cache_only=True)
    values={k:[] for k in config["studies"]["norm-control"]["candidates"]}
    for i,case in enumerate(cases):
        known=case["known_a"];u=~np.isin(np.arange(len(x)),known);native,pfn=baseline["tabicl"][i],baseline["tabpfn3"][i]
        half=core.predict(model,x,q,known,u,.5,norm_match=True)
        center=core.predict(model,x,q,known,u,0.,norm_match=True)
        result={"norm-half":half,"norm-center":center,"norm-triple":rank_mean(native,pfn,half),
                "norm-quad":rank_mean(native,pfn,half,center),"norm-pair":rank_mean(native,half),
                "norm-center-triple":rank_mean(native,pfn,center)}
        for key,v in result.items():values[key].append(v)
    values={k:np.stack(v) for k,v in values.items()}
    assert all(v.shape==(len(cases),len(q)) and np.isfinite(v).all() for v in values.values())
    out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"scores.npz",**values)
    (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"cases":cases,"seconds":time.monotonic()-start,
        "evaluation_read":False,"target_updates":0,"teacher_calls":0,"historical_heads_loaded":False,
        "geometry_derived_scales_only":True,"all_u_features_retained":True,
        "native_identity":core.identity(protocol,name,"tabicl"),"pfn_identity":core.identity(protocol,name,"tabpfn3")},indent=2)+"\n")
    print("NORM",panel,name,round(time.monotonic()-start,2),flush=True)
