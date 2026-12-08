"""Frozen three-path detector and its prespecified controls; no evaluation labels."""
import argparse
import json
import time

import numpy as np
import torch
import dual_score as core
from ensemble import rank_mean
from native_budget import predict24,SEEDS


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--panel",required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--allow-baseline-run",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    config=json.loads((core.ATTEMPT/"configs/protocol.json").read_text())
    frozen=json.loads((core.ATTEMPT/"configs/selected-ensemble.json").read_text())
    assert frozen["candidate"]=="dual-native-half"
    models={n:core.load_model(n) for n in ["native-state","rank-tail","zero-biased"]}
    run=core.ROOT/"artifacts/runs"/core.ATTEMPT.name/"ensemble-validation"/args.panel
    for group in config["panels"][args.panel]:
        protocol=group["protocol"]
        for name in group["datasets"] or core.manifest(protocol)["datasets"]:
            if args.dataset and name!=args.dataset:continue
            path=run/protocol/name
            if (path/"receipt.json").exists():print("exists",name,flush=True);continue
            start=time.monotonic()
            x,q=core.load_features(protocol,name);cases=core.load_cases(protocol,name)
            baseline=core.run_dataset(protocol,name,config["baselines"],cache_only=not args.allow_baseline_run)
            teacher_start=time.monotonic()
            teacher,folds=core.teacher_scores(x,run/"teachers"/protocol/(name+".npz"))
            teacher_seconds=time.monotonic()-teacher_start
            values={k:[] for k in config["studies"]["ensemble-validation"]["candidates"]+["native-24","native-half","tail-head","native-random-half","native-global-dose","native-zero"]}
            timings=[];selected_masks=[];random_masks=[]
            for i,case in enumerate(cases):
                a=case["known_a"];mm=core.masks(a,teacher,folds);u=~np.isin(np.arange(len(x)),a)
                selected_masks.append(mm["selected"]);random_masks.append(mm["random"])
                tick=time.monotonic()
                tail=core.predict(models["rank-tail"],x,q,a)
                half=core.predict(models["native-state"],x,q,a,mm["selected"],.5)
                native=baseline["tabicl"][i]
                main_seconds=time.monotonic()-tick
                random=core.predict(models["native-state"],x,q,a,mm["random"],.5)
                dose=core.predict(models["native-state"],x,q,a,u,1-.5*mm["selected"].sum()/u.sum())
                zero=core.predict(models["native-state"],x,q,a,mm["selected"],0.)
                source_half=core.predict(models["zero-biased"],x,q,a,mm["selected"],.5)
                budget_start=time.monotonic()
                native24=predict24(models["native-state"],x,q,a)
                per_case={"dual-native-half":rank_mean(native,tail,half),
                    "native-random-fusion":rank_mean(native,tail,random),
                    "native-global-fusion":rank_mean(native,tail,dose),
                    "native-zero-fusion":rank_mean(native,tail,zero),
                    "source-half-fusion":rank_mean(native,tail,source_half),
                    "native-prob-fusion":np.stack([native,tail,half]).astype(float).mean(0),
                    "tail-native":rank_mean(native,tail),"native-state-pair":rank_mean(native,half),
                    "tail-native-state":rank_mean(tail,half),"native-duplicated":rank_mean(native,tail,native),
                    "native-24":native24,"native-half":half,"tail-head":tail,
                    "native-random-half":random,"native-global-dose":dose,"native-zero":zero}
                for key,value in per_case.items():values[key].append(value)
                timings.append({"case":case["id"],"tail_and_half_seconds":main_seconds,
                    "native24_seconds":time.monotonic()-budget_start})
            scores={k:np.stack(v) for k,v in values.items()}
            assert all(v.shape==(len(cases),len(q)) and np.isfinite(v).all() for v in scores.values())
            path.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path/"scores.npz",**scores)
            np.savez_compressed(path/"masks.npz",selected=np.stack(selected_masks),random=np.stack(random_masks))
            receipt={"protocol":protocol,"dataset":name,"cases":cases,"candidate":frozen,
                "seconds":time.monotonic()-start,"teacher_seconds":teacher_seconds,"timings":timings,
                "target_updates":0,"evaluation_read":False,"native_24_views":24,"native_24_recipe":"three-eight-view-seeds","native_24_seeds":SEEDS,
                "all_parameters_frozen":all(not p.requires_grad for m in models.values() for p in m.parameters()),
                "scored_custom_contexts":len(cases)*7,"main_native8_from_matched_public_cache":True,
                "inputs":{m:core.identity(protocol,name,m) for m in config["baselines"]}}
            (path/"receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
            print("VALIDATED_SCORE",protocol,name,round(receipt["seconds"],2),flush=True)


if __name__=="__main__":main()
