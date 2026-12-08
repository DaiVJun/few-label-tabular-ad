"""Seal prospective predictions with source models fixed before target metrics."""
import argparse,json,time
import numpy as np
import torch
torch.set_num_threads(4)
import lightgbm as lgb
import joblib
import dual_score as core
from meta_features import build,base_margin
from meta_detector import HistoricalScoreDetector
from ensemble import rank_mean
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=[0,1],required=True);parser.add_argument("--dataset");args=parser.parse_args()
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
cfg=json.loads((core.ATTEMPT/"configs/meta-confirmation-sources.json").read_text())
frozen=json.loads((core.ATTEMPT/"configs/selected-meta.json").read_text());protocol=cfg["protocol"]
models={}
for folder in ["meta-score-v1","meta-score-plain-v1","meta-score-minimal-v1"]:
    dest=core.ROOT/"artifacts/models"/core.ATTEMPT.name/folder
    metadata=json.loads((dest/"metadata.json").read_text())
    for v,m in metadata["variants"].items():
        model=joblib.load(dest/(v+".joblib")) if v.startswith("linear") else lgb.Booster(model_file=str(dest/(v+".txt")))
        models[v]=(model,m)
state_model=core.load_model("native-state");primary=HistoricalScoreDetector()
methods=["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]
for item in cfg["sources"][args.shard::2]:
    name=item["dataset"]
    if args.dataset and name!=args.dataset:continue
    out=core.ROOT/"artifacts/runs"/core.ATTEMPT.name/"meta-score/confirmation"/protocol/name
    if (out/"receipt.json").exists():print("exists",name,flush=True);continue
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    x,q=core.load_features(protocol,name);cases=core.load_cases(protocol,name)
    base=core.run_dataset(protocol,name,methods,cache_only=False)
    values={v:[] for v in models}
    values.update({v:[] for v in ["native-pair","rank-three-expert","prob-three-expert","family-soft","state"]})
    progress=out/"progress.npz";done=0
    if progress.exists():
        with np.load(progress,allow_pickle=False) as f:
            assert f["_candidate"].item()==json.dumps(frozen,sort_keys=True)
            done=len(f["_case_ids"]);assert np.array_equal(f["_case_ids"],[c["id"] for c in cases[:done]])
            assert np.array_equal(f["_known_a"],[c["known_a"] for c in cases[:done]])
            values={k:list(f[k]) for k in values}
    for ci,c in enumerate(cases):
        if ci<done:continue
        n,p=base["tabicl"][ci],base["tabpfn3"][ci];t=base["tactic-noisy"]
        u=~np.isin(np.arange(len(x)),c["known_a"])
        s=core.predict(state_model,x,q,c["known_a"],u,.5,center_offset=.5)
        features=build(n,p,s,t,len(x),x.shape[1]);b=base_margin(n,p);result={}
        for v,(model,m) in models.items():
            xx=features[:,m["feature_indices"]]
            if v.startswith("linear"):score=model[0].decision_function(model[1].transform(xx))
            else:score=model.predict(xx,raw_score=True,num_threads=4)+(b if m["base_offset"] else 0)
            result[v]=score
        assert np.array_equal(result["plain-no-state"],primary.combine(n,p,t,len(x),x.shape[1]))
        result.update({"native-pair":.5*n.astype(float)+.5*p.astype(float),"rank-three-expert":rank_mean(n,p,t),
            "prob-three-expert":np.stack([n,p,t]).astype(float).mean(0),
            "family-soft":.25*n.astype(float)+.25*s.astype(float)+.5*p.astype(float),"state":s})
        for k,v in result.items():values[k].append(v)
        temp=out/"progress.tmp.npz"
        np.savez_compressed(temp,**{k:np.stack(v) for k,v in values.items()},
            _candidate=np.asarray(json.dumps(frozen,sort_keys=True)),_case_ids=np.asarray([c["id"] for c in cases[:ci+1]]),
            _known_a=np.asarray([c["known_a"] for c in cases[:ci+1]]))
        temp.replace(progress);print("METACASE",name,ci+1,len(cases),flush=True)
    values={k:np.stack(v) for k,v in values.items()}
    assert all(v.shape==(len(cases),len(q)) and np.isfinite(v).all() for v in values.values())
    np.savez_compressed(out/"scores.npz",**values);progress.unlink(missing_ok=True)
    (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"seconds":time.monotonic()-start,
        "case_ids":[c["id"] for c in cases],"known_a":[c["known_a"] for c in cases],"candidate":frozen,
        "evaluation_read":False,"historical_training_sources":67,"historical_unique_query_labels":55823,"target_updates":0,
        "baseline_identities":{m:core.identity(protocol,name,m) for m in methods}},indent=2)+"\n")
    print("META_CONFIRMATION_SEALED",name,round(time.monotonic()-start,2),flush=True)
