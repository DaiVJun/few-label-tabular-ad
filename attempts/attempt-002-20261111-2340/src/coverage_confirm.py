"""Seal the fixed positive-reference method and its prespecified explanation controls."""
import argparse,json,time
import numpy as np
import torch
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
import lightgbm as lgb
import dual_score as core
from coverage_detector import teacher,PositiveReferenceDetector,SCORE_COLUMNS
from coverage_features import build as geometry_features
from meta_features import build as score_features,base_margin
from ensemble import rank_mean
parser=argparse.ArgumentParser();parser.add_argument("--shard",type=int,choices=[0,1],required=True);parser.add_argument("--dataset");args=parser.parse_args()
cfg=json.loads((core.ATTEMPT/"configs/coverage-confirmation-sources.json").read_text());protocol=cfg["protocol"]
recipe=json.loads((core.ATTEMPT/"configs/selected-coverage.json").read_text());primary=PositiveReferenceDetector()
models={}
for folder,kind in [("coverage-score-v1","ordinary"),("calibration-score-v1","held"),("calibration-ablation-score-v1","held"),("positive-background-score-v1","positive")]:
    dest=core.ROOT/"artifacts/models"/core.ATTEMPT.name/folder;meta=json.loads((dest/"metadata.json").read_text())
    for v,m in meta["variants"].items():models[v]=(lgb.Booster(model_file=str(dest/(v+".txt"))),kind,m)
methods=["tabicl","tabicl-16","tabpfn3","iclad-port-20a","deep-sad","tactic-noisy"]
for item in cfg["sources"][args.shard::2]:
    name=item["dataset"]
    if args.dataset and name!=args.dataset:continue
    out=core.ROOT/"artifacts/runs"/core.ATTEMPT.name/"coverage-score/confirmation"/protocol/name
    if (out/"receipt.json").exists():continue
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic();x,q=core.load_features(protocol,name);cases=core.load_cases(protocol,name)
    baseline=core.run_dataset(protocol,name,methods,cache_only=False)
    extra=["native-pair","rank-three-held","prob-three-held","held-teacher","positive-teacher","random-teacher",
        "positive-affinity","a-nearness","u-isolation","held-head-full-teacher","held-head-positive-teacher"]
    values={v:[] for v in list(models)+extra};progress=out/"progress.npz";done=0
    if progress.exists():
        with np.load(progress,allow_pickle=False) as f:
            assert f["_recipe"].item()==json.dumps(recipe,sort_keys=True)
            done=len(f["_case_ids"]);assert np.array_equal(f["_case_ids"],[c["id"] for c in cases[:done]])
            assert np.array_equal(f["_known_a"],[c["known_a"] for c in cases[:done]])
            values={k:list(f[k]) for k in values}
    for ci,c in enumerate(cases):
        if ci<done:continue
        a=np.asarray(c["known_a"]);n,p,t0=baseline["tabicl"][ci],baseline["tabpfn3"][ci],baseline["tactic-noisy"]
        th,cal=teacher(x,a,q,"held",True);tp=teacher(x,a,q,"positive");tr=teacher(x,a,q,"random")
        geo=geometry_features(x,a,q)
        def features(t):return score_features(n,p,n,t,len(x),x.shape[1])[:,SCORE_COLUMNS]
        plain=features(t0);held=features(th)
        arrays={"ordinary":np.column_stack([plain,geo]),"held":np.column_stack([held,np.tile(cal,(len(q),1)),geo]),
            "positive":np.column_stack([features(tp),geo[:,:3]]),"random":np.column_stack([features(tr),geo[:,:3]])}
        b=base_margin(n,p);result={}
        for v,(m,kind,meta) in models.items():
            use=meta.get("context_mode",kind)
            result[v]=m.predict(arrays[use][:,meta["feature_indices"]],raw_score=True,num_threads=4)+(b if meta["base_offset"] else 0)
        assert np.array_equal(result["held-point"],primary.combine(x,a,q,n,p,th))
        result.update({"native-pair":.5*n.astype(float)+.5*p.astype(float),
            "rank-three-held":rank_mean(n,p,th),"prob-three-held":np.stack([n,p,th]).astype(float).mean(0),
            "held-teacher":th,"positive-teacher":tp,"random-teacher":tr,"positive-affinity":-geo[:,2],"a-nearness":-geo[:,0],"u-isolation":geo[:,1],
            "held-head-full-teacher":primary.model.predict(np.column_stack([plain,geo[:,:3]]),raw_score=True,num_threads=4),
            "held-head-positive-teacher":primary.model.predict(arrays["positive"],raw_score=True,num_threads=4)})
        for k,v in result.items():values[k].append(v)
        temp=out/"progress.tmp.npz";np.savez_compressed(temp,**{k:np.stack(v) for k,v in values.items()},
            _recipe=np.asarray(json.dumps(recipe,sort_keys=True)),_case_ids=np.asarray([c["id"] for c in cases[:ci+1]]),
            _known_a=np.asarray([c["known_a"] for c in cases[:ci+1]]));temp.replace(progress)
        print("COVERAGE_CONFIRM_CASE",name,ci+1,len(cases),flush=True)
    np.savez_compressed(out/"scores.npz",**{k:np.stack(v) for k,v in values.items()});progress.unlink(missing_ok=True)
    (out/"receipt.json").write_text(json.dumps({"protocol":protocol,"dataset":name,"recipe":recipe,
        "seconds":time.monotonic()-start,"known_a":[c["known_a"] for c in cases],"case_ids":[c["id"] for c in cases],
        "target_updates":0,"evaluation_read":False,"all_model_parameters_frozen":True,
        "baseline_identities":{m:core.identity(protocol,name,m) for m in methods}},indent=2)+"\n")
    print("COVERAGE_CONFIRM_SEALED",name,round(time.monotonic()-start,2),flush=True)
