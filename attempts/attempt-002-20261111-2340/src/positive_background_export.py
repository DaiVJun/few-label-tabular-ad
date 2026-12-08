"""Matched known-positive versus random-U removal from the frozen teacher context."""
import argparse,json,time
import numpy as np
import pandas as pd
import torch
import dual_score as core
from src.baselines.run import load_scores
from meta_features import build,NAMES
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=[0,1],required=True);args=parser.parse_args()
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
cfg=json.loads((core.ATTEMPT/"configs/meta-coverage.json").read_text());ix=[i for i,n in enumerate(NAMES) if "state" not in n]
for item in cfg["sources"][args.shard::2]:
    protocol,name=item["protocol"],item["dataset"];out=core.ROOT/"artifacts/data/derived"/core.ATTEMPT.name/"meta-positive-background-v1/features"/protocol/name
    if (out/"receipt.json").exists():continue
    start=time.monotonic();x,q=core.load_features(protocol,name);cases=core.load_cases(protocol,name)
    n,p=[load_scores(protocol,name,m) for m in ["tabicl","tabpfn3"]]
    h=pd.util.hash_pandas_object(pd.DataFrame(x),index=False).to_numpy();values={k:[] for k in ["positive","random"]};done=0
    out.mkdir(parents=True,exist_ok=True);progress=out/"progress.npz"
    if progress.exists():
        with np.load(progress,allow_pickle=False) as f:
            done=len(f["case_ids"]);assert np.array_equal(f["case_ids"],[c["id"] for c in cases[:done]])
            values={k:list(f[k]) for k in values}
    for ci,c in enumerate(cases):
        if ci<done:continue
        a=np.asarray(c["known_a"]);u=np.setdiff1d(np.arange(len(x)),a);random=u[np.argsort(h[u],kind="stable")[:20]]
        for k,remove in [("positive",a),("random",random)]:
            support=np.setdiff1d(np.arange(len(x)),remove)
            t=core.tactic(x[support],q,core.profiles()["methods"]["tactic-noisy"])
            values[k].append(build(n[ci],p[ci],n[ci],t,len(x),x.shape[1])[:,ix])
        temp=out/"progress.tmp.npz";np.savez_compressed(temp,**{k:np.stack(v) for k,v in values.items()},
            case_ids=np.asarray([c["id"] for c in cases[:ci+1]]));temp.replace(progress)
    np.savez_compressed(out/"features.npz",**{k:np.stack(v) for k,v in values.items()},case_ids=np.asarray([c["id"] for c in cases]))
    progress.unlink(missing_ok=True)
    (out/"receipt.json").write_text(json.dumps({"evaluation_read":False,"removed_rows_each":20,
        "positive":"all given20A removed, everyU retained","random":"20feature-hashed U removed, given20A retained",
        "target_updates":0,"calls":2*len(cases),"seconds":time.monotonic()-start},indent=2)+"\n")
    print("POSITIVE_BACKGROUND",name,round(time.monotonic()-start,2),flush=True)
