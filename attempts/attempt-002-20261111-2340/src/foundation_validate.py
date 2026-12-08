"""Frozen native-foundation model and label-state controls, independent by source."""
import argparse
import fcntl
import json
import time

import numpy as np
import torch
import dual_score as core
from ensemble import rank_mean
from native_budget import predict24


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=[0,1],required=True)
    parser.add_argument("--panel",default="foundation-confirmation");parser.add_argument("--dataset")
    args=parser.parse_args()
    if args.dataset:
        lock_dir=core.ROOT/"artifacts/runs"/core.ATTEMPT.name/"locks";lock_dir.mkdir(parents=True,exist_ok=True)
        task_lock=(lock_dir/(args.panel+"--"+args.dataset+"--validate.lock")).open("a")
        fcntl.flock(task_lock,fcntl.LOCK_EX)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    config=json.loads((core.ATTEMPT/"configs/protocol.json").read_text())
    frozen=json.loads((core.ATTEMPT/"configs/selected-foundation.json").read_text())
    tasks=[(g["protocol"],n) for g in config["panels"][args.panel] for n in g["datasets"]]
    model=core.load_model("native-state")
    run=core.ROOT/"artifacts/runs"/core.ATTEMPT.name/"foundation-validation"/args.panel
    for protocol,name in tasks[args.shard::2]:
        if args.dataset and name!=args.dataset:continue
        out=run/protocol/name
        if (out/"receipt.json").exists():print("exists",name,flush=True);continue
        start=time.monotonic();x,q=core.load_features(protocol,name);cases=core.load_cases(protocol,name)
        base=core.run_dataset(protocol,name,config["baselines"],cache_only=False)
        teacher,fold=core.teacher_scores(x,run/"teachers"/protocol/(name+".npz"))
        values={k:[] for k in config["studies"]["foundation-validation"]["candidates"]+["native-24","native-half","native-extra8"]}
        selections=[];randoms=[]
        for i,c in enumerate(cases):
            known=c["known_a"];mm=core.masks(known,teacher,fold);u=~np.isin(np.arange(len(x)),known)
            native,pfn=base["tabicl"][i],base["tabpfn3"][i]
            half=core.predict(model,x,q,known,mm["selected"],.5)
            random=core.predict(model,x,q,known,mm["random"],.5)
            dose=core.predict(model,x,q,known,u,1-.5*mm["selected"].sum()/u.sum())
            zero=core.predict(model,x,q,known,mm["selected"],0.)
            extra=core.predict(model,x,q,known,seed=20261108)
            native24=predict24(model,x,q,known)
            scores={"foundation-state":rank_mean(native,pfn,half),"native-foundation-rank":rank_mean(native,pfn),
                "native-foundation-prob":np.stack([native,pfn]).astype(float).mean(0),
                "matched-native-ensemble":rank_mean(native,pfn,extra),"native-budget-ensemble":rank_mean(native24,native24,pfn),
                "random-state-ensemble":rank_mean(native,pfn,random),"global-state-ensemble":rank_mean(native,pfn,dose),
                "zero-state-ensemble":rank_mean(native,pfn,zero),"probability-state-ensemble":np.stack([native,pfn,half]).astype(float).mean(0),
                "proxy-state-ensemble":rank_mean(native,pfn,native),"no-pfn-state":rank_mean(native,half),
                "no-ordinary-state":rank_mean(pfn,half),"native-24":native24,"native-half":half,"native-extra8":extra}
            for key,v in scores.items():values[key].append(v)
            selections.append(mm["selected"]);randoms.append(mm["random"])
        values={k:np.stack(v) for k,v in values.items()}
        assert all(v.shape==(len(cases),len(q)) and np.isfinite(v).all() for v in values.values())
        out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"scores.npz",**values)
        np.savez_compressed(out/"masks.npz",selected=np.stack(selections),random=np.stack(randoms))
        receipt={"protocol":protocol,"dataset":name,"cases":cases,"candidate":frozen,"seconds":time.monotonic()-start,
            "target_updates":0,"evaluation_read":False,"historical_heads_loaded":False,"all_parameters_frozen":all(not p.requires_grad for p in model.parameters()),
            "native24_recipe":"three-eight-view-seeds","native_extra8_seed":20261108,
            "inputs":{m:core.identity(protocol,name,m) for m in config["baselines"]}}
        (out/"receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
        print("FOUNDATION_VALIDATED",name,round(receipt["seconds"],2),flush=True)


if __name__=="__main__":main()
