"""Prespecified backbone-view seed08 replay with the original source combiner frozen."""
import argparse,json,time
import numpy as np
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from coverage_detector import PositiveReferenceDetector
from dual_score import ROOT,ATTEMPT,load_features,load_cases,profiles
from src.baselines.run import predict
parser=argparse.ArgumentParser();parser.add_argument("--dataset");args=parser.parse_args()
cfg=json.loads((ATTEMPT/"configs/coverage-confirmation-sources.json").read_text());protocol=cfg["protocol"]
detector=PositiveReferenceDetector();ps={m:{**profiles()["methods"][m],"seed":20261108} for m in ["tabicl","tabpfn3"]}
for item in cfg["sources"]:
    name=item["dataset"]
    if args.dataset and name!=args.dataset:continue
    out=ROOT/"artifacts/runs"/ATTEMPT.name/"coverage-score/backbone-seed08"/protocol/name
    if (out/"receipt.json").exists():continue
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic();x,q=load_features(protocol,name);cases=load_cases(protocol,name)
    sealed=ROOT/"artifacts/runs"/ATTEMPT.name/"coverage-score/confirmation"/protocol/name/"scores.npz"
    with np.load(sealed,allow_pickle=False) as f:t=f["held-teacher"]
    values={k:[] for k in ["tabicl","tabpfn3","native-pair","held-point"]};progress=out/"progress.npz";done=0
    if progress.exists():
        with np.load(progress,allow_pickle=False) as f:
            assert np.array_equal(f["_case_ids"],[c["id"] for c in cases[:len(f["_case_ids"])]])
            done=len(f["_case_ids"]);assert np.array_equal(f["_known_a"],[c["known_a"] for c in cases[:done]]);values={k:list(f[k]) for k in values}
    for ci,c in enumerate(cases):
        if ci<done:continue
        n,p=[predict(x,q,[c],ps[m],"cuda")[0] for m in ["tabicl","tabpfn3"]]
        result={"tabicl":n,"tabpfn3":p,"native-pair":.5*n.astype(float)+.5*p.astype(float),
            "held-point":detector.combine(x,np.asarray(c["known_a"]),q,n,p,t[ci])}
        for k,v in result.items():values[k].append(v)
        temp=out/"progress.tmp.npz";np.savez_compressed(temp,**{k:np.stack(v) for k,v in values.items()},
            _case_ids=np.asarray([c["id"] for c in cases[:ci+1]]),_known_a=np.asarray([c["known_a"] for c in cases[:ci+1]]));temp.replace(progress)
        print("BACKBONE_SEED08_CASE",name,ci+1,len(cases),flush=True)
    np.savez_compressed(out/"scores.npz",**{k:np.stack(v) for k,v in values.items()});progress.unlink(missing_ok=True)
    (out/"receipt.json").write_text(json.dumps({"profiles":ps,"source_combiner_unchanged":True,"teacher_seed_unchanged":20261108,
        "target_updates":0,"evaluation_read":False,"known_a":[c["known_a"] for c in cases],"seconds":time.monotonic()-start},indent=2)+"\n")
    print("BACKBONE_SEED08_SEALED",name,flush=True)
