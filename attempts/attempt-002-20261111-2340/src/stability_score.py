"""Repeat only teacher partition randomness; frozen detector parameters unchanged."""
import argparse
import json
import time
import numpy as np
import torch
import dual_score as core
from ensemble import rank_mean
from src.baselines.run import load_scores

parser=argparse.ArgumentParser();parser.add_argument("--panel",required=True);args=parser.parse_args()
config=json.loads((core.ATTEMPT/"configs/protocol.json").read_text())
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
model=core.load_model("native-state")
base=core.ROOT/"artifacts/runs"/core.ATTEMPT.name
for group in config["panels"][args.panel]:
    protocol=group["protocol"]
    for name in group["datasets"] or core.manifest(protocol)["datasets"]:
        target=base/"stability"/args.panel/protocol/name
        if (target/"receipt.json").exists():continue
        start=time.monotonic();x,q=core.load_features(protocol,name);cases=core.load_cases(protocol,name)
        with np.load(base/"ensemble-validation"/args.panel/protocol/name/"scores.npz",allow_pickle=False) as f:
            tail=f["tail-head"];primary=f["dual-native-half"]
        native=load_scores(protocol,name,"tabicl")
        result={"fold-20261108":primary}
        for seed in config["stability"]["fold_seeds"][1:]:
            teacher,fold=core.teacher_scores(x,base/"stability/teachers"/str(seed)/protocol/(name+".npz"),seed=seed)
            values=[]
            for i,c in enumerate(cases):
                mask=core.masks(c["known_a"],teacher,fold)["selected"]
                half=core.predict(model,x,q,c["known_a"],mask,.5)
                values.append(rank_mean(native[i],tail[i],half))
            result["fold-"+str(seed)]=np.stack(values)
        target.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target/"scores.npz",**result)
        (target/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"cases":cases,
            "seconds":time.monotonic()-start,"evaluation_read":False,"target_updates":0,
            "new_half_contexts":len(cases)*2,"teacher_fold_calls":4,"main_not_reselected":True})+"\n")
        print("STABILITY",name,round(time.monotonic()-start,2),flush=True)
