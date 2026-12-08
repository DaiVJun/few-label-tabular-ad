"""A-held-out teacher calibration using only the current20A and an unlabeled reference."""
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
names=[NAMES[i] for i in ix]+["a_teacher_enrichment","a_teacher_rank_sd","a_teacher_high_fraction"]
ledger=[]
for item in cfg["sources"][args.shard::2]:
    protocol,name=item["protocol"],item["dataset"];out=core.ROOT/"artifacts/data/derived"/core.ATTEMPT.name/"meta-calibration-v1/features"/protocol/name
    if (out/"receipt.json").exists():continue
    start=time.monotonic();x,q=core.load_features(protocol,name);cases=core.load_cases(protocol,name)
    n,p=[load_scores(protocol,name,m) for m in ["tabicl","tabpfn3"]]
    h=pd.util.hash_pandas_object(pd.DataFrame(x),index=False).to_numpy();values=[];teachers=[];stats=[];done=0
    out.mkdir(parents=True,exist_ok=True);progress=out/"progress.npz"
    if progress.exists():
        with np.load(progress,allow_pickle=False) as f:
            done=len(f["case_ids"]);assert np.array_equal(f["case_ids"],[c["id"] for c in cases[:done]])
            values=list(f["X"]);teachers=list(f["teacher"]);stats=list(f["calibration"])
    for ci,c in enumerate(cases):
        if ci<done:continue
        a=np.asarray(c["known_a"]);u=np.setdiff1d(np.arange(len(x)),a)
        size=min(256,len(u)//3);ref=u[np.argsort(h[u],kind="stable")[:size]]
        support=np.setdiff1d(u,ref);assert set(support).isdisjoint(set(a)|set(ref))
        score=core.tactic(x[support],np.concatenate([x[a],x[ref],q]),core.profiles()["methods"]["tactic-noisy"])
        sa,su,t=score[:20],score[20:20+len(ref)],score[20+len(ref):]
        u_order=np.sort(su);r=(np.searchsorted(u_order,sa,"left")+np.searchsorted(u_order,sa,"right"))/(2*len(su))
        stat=np.array([r.mean(),r.std(),np.mean(r>=.9)],dtype=np.float32)
        xx=build(n[ci],p[ci],n[ci],t,len(x),x.shape[1])[:,ix]
        values.append(np.column_stack([xx,np.tile(stat,(len(q),1))]));teachers.append(t);stats.append(stat)
        temp=out/"progress.tmp.npz";np.savez_compressed(temp,X=np.stack(values),teacher=np.stack(teachers),calibration=np.stack(stats),
            case_ids=np.asarray([c["id"] for c in cases[:ci+1]]));temp.replace(progress)
    np.savez_compressed(out/"features.npz",X=np.stack(values),teacher=np.stack(teachers),calibration=np.stack(stats),
        case_ids=np.asarray([c["id"] for c in cases]))
    progress.unlink(missing_ok=True)
    row={"protocol":protocol,"dataset":name,"feature_names":names,"shape":list(np.stack(values).shape),
        "teacher_support":"U excluding the fixed feature-hashed reference; A and reference always held out",
        "calibration":"A-positive enrichment against an unlabeled mixture, not verified normal calibration or targetAUROC",
        "query_labels_read":False,"target_given_labels":20,"confirmed_normals":0,"teacher_calls":len(cases),"target_updates":0,
        "seconds":time.monotonic()-start}
    (out/"receipt.json").write_text(json.dumps(row,indent=2)+"\n");ledger.append(row)
    print("A_CALIBRATION_SEALED",name,round(time.monotonic()-start,2),flush=True)
(core.ATTEMPT/"evidence"/f"calibration-export-shard{args.shard}.json").write_text(json.dumps(ledger,indent=2)+"\n")
