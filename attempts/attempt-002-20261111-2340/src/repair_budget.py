"""Complete only missing canonical native-budget controls; preserve main arrays."""
import argparse
import json
import time
import numpy as np
import torch
import dual_score as core
from native_budget import predict24,SEEDS

parser=argparse.ArgumentParser();parser.add_argument("--panel",required=True);args=parser.parse_args()
config=json.loads((core.ATTEMPT/"configs/protocol.json").read_text())
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
model=core.load_model("native-state")
run=core.ROOT/"artifacts/runs"/core.ATTEMPT.name/"ensemble-validation"/args.panel
for group in config["panels"][args.panel]:
    protocol=group["protocol"]
    for name in group["datasets"] or core.manifest(protocol)["datasets"]:
        path=run/protocol/name
        receipt=json.loads((path/"receipt.json").read_text())
        if receipt.get("native_24_recipe")=="three-eight-view-seeds" or (path/"native-budget.npz").exists():continue
        start=time.monotonic();x,q=core.load_features(protocol,name);cases=core.load_cases(protocol,name)
        value=np.stack([predict24(model,x,q,c["known_a"]) for c in cases])
        np.savez_compressed(path/"native-budget.npz",**{"native-24":value})
        (path/"native-budget.json").write_text(json.dumps({"method":"native-24","recipe":"three-eight-view-seeds","seeds":SEEDS,
            "case_manifest":cases,"seconds":time.monotonic()-start,"evaluation_read":False,"target_updates":0,
            "original_main_scores_preserved":True,"reason":"direct request for 24 generated only 16 on the four-feature source"})+"\n")
        print("BUDGET_REPAIRED",name,round(time.monotonic()-start,2),flush=True)
