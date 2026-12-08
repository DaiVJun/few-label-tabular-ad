"""Validation of one fixed soft-state recipe and explanatory controls, before metric access."""
import argparse,json,time
import numpy as np
import torch
import dual_score as core
from ensemble import rank_mean

parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=[0,1],required=True);parser.add_argument("--dataset");parser.add_argument("--panel",default="state-confirmation");args=parser.parse_args()
config=json.loads((core.ATTEMPT/"configs/protocol.json").read_text())
frozen=json.loads((core.ATTEMPT/("configs/selected-family.json" if args.panel=="family-confirmation" else "configs/selected-contrast.json")).read_text())
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
model=core.load_model("native-state")
tasks=[(g["protocol"],n) for g in config["panels"][args.panel] for n in g["datasets"]]
base=core.ROOT/"artifacts/runs"/core.ATTEMPT.name/"contrast-validation"/args.panel
def mean(*a):return np.stack(a).astype(float).mean(0)
for protocol,name in tasks[args.shard::2]:
    if args.dataset and name!=args.dataset:continue
    out=base/protocol/name
    if (out/"receipt.json").exists():print("exists",name,flush=True);continue
    out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();x,q=core.load_features(protocol,name);cases=core.load_cases(protocol,name)
    baseline=core.run_dataset(protocol,name,config["baselines"],cache_only=False)
    values={k:[] for k in config["studies"]["contrast-validation"]["candidates"]}
    completed=0;progress=out/"progress.npz"
    if progress.exists():
        with np.load(progress,allow_pickle=False) as f:
            assert f["_candidate"].item()==json.dumps(frozen,sort_keys=True)
            completed=len(f["_case_ids"])
            assert np.array_equal(f["_case_ids"],[c["id"] for c in cases[:completed]])
            assert np.array_equal(f["_known_a"],[c["known_a"] for c in cases[:completed]])
            assert set(f.files)==set(values)|{"_candidate","_case_ids","_known_a"}
            values={k:list(f[k]) for k in values}
            assert all(len(v)==completed for v in values.values())
    for i,case in enumerate(cases):
        if i<completed:continue
        known=case["known_a"];u=~np.isin(np.arange(len(x)),known)
        ordinary,pfn=baseline["tabicl"][i],baseline["tabpfn3"][i]
        half=core.predict(model,x,q,known,u,.5,center_offset=.5)
        origin=core.predict(model,x,q,known,u,.5)
        meanonly=core.predict(model,x,q,known,u,1.,center_offset=-.5)
        norm=core.predict(model,x,q,known,u,.5,norm_match=True)
        center=core.predict(model,x,q,known,u,0.,center_offset=1.)
        weak=core.predict(model,x,q,known,u,.75,center_offset=.25)
        strong=core.predict(model,x,q,known,u,.25,center_offset=.75)
        extra=core.predict(model,x,q,known,seed=20261108)
        extra2=core.predict(model,x,q,known,seed=20261109)
        repeat=core.predict(model,x,q,known,u,.5,seed=20261108,center_offset=.5)
        repeat2=core.predict(model,x,q,known,u,.5,seed=20261109,center_offset=.5)
        native24=mean(ordinary,extra,extra2)
        result={"contrast-state":mean(ordinary,pfn,half),"native-foundation-prob":mean(ordinary,pfn),
            "native-foundation-rank":rank_mean(ordinary,pfn),"contrast-state-rank":rank_mean(ordinary,pfn,half),
            "same-budget-native":mean(ordinary,pfn,extra),"larger-budget-native":mean(native24,native24,pfn),
            "proxy-duplicate":mean(ordinary,pfn,ordinary),"origin-half":mean(ordinary,pfn,origin),
            "mean-only":mean(ordinary,pfn,meanonly),"matched-norm":mean(ordinary,pfn,norm),
            "class-center":mean(ordinary,pfn,center),"no-pfn":mean(ordinary,half),"no-ordinary":mean(pfn,half),
            "contrast-only":half,"contrast-quarter":mean(ordinary,pfn,strong),"contrast-three-quarter":mean(ordinary,pfn,weak),
            "view-seed08":mean(extra,pfn,repeat),"view-seed09":mean(extra2,pfn,repeat2),"native-24":native24}
        for k,v in result.items():values[k].append(v)
        tmp=out/"progress.tmp.npz"
        np.savez_compressed(tmp,**{k:np.stack(v) for k,v in values.items()},
            _candidate=np.asarray(json.dumps(frozen,sort_keys=True)),
            _case_ids=np.asarray([c["id"] for c in cases[:i+1]]),
            _known_a=np.asarray([c["known_a"] for c in cases[:i+1]]))
        tmp.replace(progress)
        print("STATECASE",name,i+1,len(cases),flush=True)
    values={k:np.stack(v) for k,v in values.items()}
    assert all(v.shape==(len(cases),len(q)) and np.isfinite(v).all() for v in values.values())
    out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"scores.npz",**values)
    (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"cases":cases,"seconds":time.monotonic()-start,
        "candidate":frozen,"evaluation_read":False,"target_updates":0,"teacher_calls":0,"historical_heads_loaded":False,
        "all_parameters_frozen":all(not p.requires_grad for p in model.parameters()),
        "all_u_features_retained":True,"main_seed":20261107,"repeated_tc_seeds":[20261108,20261109],"main_pfn_seed_unchanged":True,
        "native24":"three fixed8-view seeds, probability mean; larger28 reference preserves2:1 TC/PFN branch mass",
        "baseline_identities":{m:core.identity(protocol,name,m) for m in config["baselines"]}},indent=2)+"\n")
    progress.unlink(missing_ok=True)
    print("CONTRAST_VALIDATED",name,round(time.monotonic()-start,2),flush=True)
