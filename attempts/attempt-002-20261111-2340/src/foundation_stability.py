"""Prespecified teacher-partition sensitivity for the frozen source-free method."""
import argparse,fcntl,json,time
import numpy as np
import torch
import dual_score as core
from src.baselines.run import load_scores
from ensemble import rank_mean

parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=[0,1],required=True);parser.add_argument("--panel",default="foundation-confirmation");parser.add_argument("--dataset");args=parser.parse_args()
if args.dataset:
    lock_dir=core.ROOT/"artifacts/runs"/core.ATTEMPT.name/"locks";lock_dir.mkdir(parents=True,exist_ok=True)
    task_lock=(lock_dir/(args.panel+"--"+args.dataset+"--stability.lock")).open("a")
    fcntl.flock(task_lock,fcntl.LOCK_EX)
config=json.loads((core.ATTEMPT/"configs/protocol.json").read_text())
tasks=[(g["protocol"],n) for g in config["panels"][args.panel] for n in g["datasets"]]
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
model=core.load_model("native-state");base=core.ROOT/"artifacts/runs"/core.ATTEMPT.name
for protocol,name in tasks[args.shard::2]:
    if args.dataset and name!=args.dataset:continue
    out=base/"foundation-stability"/protocol/name
    if (out/"receipt.json").exists():continue
    start=time.monotonic();x,q=core.load_features(protocol,name);cases=core.load_cases(protocol,name)
    native=load_scores(protocol,name,"tabicl");pfn=load_scores(protocol,name,"tabpfn3")
    with np.load(base/"foundation-validation"/args.panel/protocol/name/"scores.npz",allow_pickle=False) as f:primary=f["foundation-state"]
    values={"fold-20261108":primary}
    for seed in [20261109,20261110]:
        teacher,fold=core.teacher_scores(x,base/"foundation-stability/teachers"/str(seed)/protocol/(name+".npz"),seed)
        result=[]
        for i,c in enumerate(cases):
            mask=core.masks(c["known_a"],teacher,fold)["selected"]
            half=core.predict(model,x,q,c["known_a"],mask,.5)
            result.append(rank_mean(native[i],pfn[i],half))
        values["fold-"+str(seed)]=np.stack(result)
    out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"scores.npz",**values)
    (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"cases":cases,"evaluation_read":False,
        "target_updates":0,"seconds":time.monotonic()-start,"main_not_reselected":True})+"\n")
    print("FOUNDATION_STABILITY",name,round(time.monotonic()-start,2),flush=True)
